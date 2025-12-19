#!/usr/bin/env python3
"""
Run the demo pipeline on the 10 dev videos and grade the results.
PARALLELIZED VERSION - runs multiple questions concurrently.
"""

import asyncio
import json
import sys
from pathlib import Path
from datetime import datetime

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from run_demo_one_video import (
    find_video_file,
    extract_frames_ffmpeg,
    extract_frames_opencv,
    generate_captions,
    sort_captions,
    embed_captions,
    generate_logs,
)
from one_question_demo import run_one_question_demo
from load_dataset import load_hourvideo


# Semaphore to limit concurrent API calls (avoid rate limits)
CONCURRENT_QUESTIONS = 2  # Adjust based on your API rate limits


async def answer_single_question(video_dir, q_data, semaphore, question_num, total_questions):
    """Answer a single question with rate limiting"""
    async with semaphore:
        print(f"\n[{question_num}/{total_questions}] Starting: {q_data['question'][:80]}...")

        try:
            answer_result = await run_one_question_demo(
                str(video_dir),
                q_data['question'],
                uid=q_data['qid']
            )

            # Extract the final answer from critic_re_evaluation
            final_answer = answer_result.get('critic_re_evaluation', {})
            if not isinstance(final_answer, dict):
                final_answer = {}

            result_entry = {
                "qid": q_data['qid'],
                "question": q_data['question'],
                "predicted_answer": final_answer.get('answer'),
                "reasoning": final_answer.get('reasoning'),
                "frames": final_answer.get('evidence_frame_numbers', []),
                "correct_answer": q_data.get('correct_answer'),
                "task": q_data['task'],
                "full_result": answer_result  # Store complete result for debugging
            }

            # Check correctness
            if q_data.get('correct_answer'):
                is_correct = result_entry['predicted_answer'] == q_data['correct_answer']
                result_entry['is_correct'] = is_correct
                status = '✓' if is_correct else '✗'
                print(f"[{question_num}/{total_questions}] {status} Predicted: {result_entry['predicted_answer']} | Correct: {q_data['correct_answer']}")
            else:
                print(f"[{question_num}/{total_questions}] ✓ Predicted: {result_entry['predicted_answer']}")

            return result_entry

        except Exception as e:
            print(f"[{question_num}/{total_questions}] ❌ Error: {e}")
            return {
                "qid": q_data['qid'],
                "question": q_data['question'],
                "error": str(e)
            }


async def process_video(video_uid, questions_data, video_base_dir, results_dir):
    """Process one video with all its questions (parallelized)"""

    video_dir = Path(video_base_dir) / video_uid

    print(f"\n{'='*80}")
    print(f"Processing: {video_uid}")
    print(f"Questions: {len(questions_data)}")
    print(f"{'='*80}\n")

    # Step 1: Find video
    try:
        video_file = find_video_file(video_dir)
        print(f"✓ Found video: {video_file.name}")
    except Exception as e:
        print(f"❌ Error finding video: {e}")
        return {"error": str(e), "video_uid": video_uid}

    # Step 2: Extract frames
    frames_dir = video_dir / "frames"
    if not frames_dir.exists() or len(list(frames_dir.glob("*.jpg"))) < 10:
        print("⏳ Extracting frames (1 FPS)...")
        try:
            extract_frames_ffmpeg(video_file, frames_dir, every_seconds=1)
            n_frames = len(list(frames_dir.glob("*.jpg")))
            print(f"✓ Extracted {n_frames} frames")
        except Exception as e:
            print(f"⚠️  ffmpeg failed, trying OpenCV: {e}")
            try:
                extract_frames_opencv(video_file, frames_dir, every_seconds=1)
                n_frames = len(list(frames_dir.glob("*.jpg")))
                print(f"✓ Extracted {n_frames} frames")
            except Exception as e2:
                print(f"❌ Frame extraction failed: {e2}")
                return {"error": f"Frame extraction failed: {e2}", "video_uid": video_uid}
    else:
        n_frames = len(list(frames_dir.glob("*.jpg")))
        print(f"✓ Using existing {n_frames} frames")

    # Step 3: Generate captions
    captions_dir = video_dir / "captions"
    captions_file = captions_dir / "frame_captions.json"
    if not captions_file.exists():
        print("⏳ Generating frame captions with VLM...")
        try:
            await generate_captions(frames_dir, captions_dir)
            print(f"✓ Generated captions")
        except Exception as e:
            print(f"❌ Caption generation failed: {e}")
            return {"error": f"Caption generation failed: {e}", "video_uid": video_uid}
    else:
        print("✓ Using existing captions")

    # Step 4: Sort captions
    sorted_file = captions_dir / "frame_captions_sorted.json"
    if not sorted_file.exists():
        print("⏳ Sorting captions...")
        try:
            sorted_file = sort_captions(captions_dir)
            print("✓ Sorted captions")
        except Exception as e:
            print(f"❌ Sorting failed: {e}")
            return {"error": f"Sorting failed: {e}", "video_uid": video_uid}
    else:
        print("✓ Using existing sorted captions")

    # Step 5: Embed captions
    embeddings_file = captions_dir / "frame_captions_sorted_embeddings.jsonl"
    if not embeddings_file.exists():
        print("⏳ Embedding captions...")
        try:
            await embed_captions(sorted_file)
            print("✓ Embedded captions")
        except Exception as e:
            print(f"❌ Embedding failed: {e}")
            return {"error": f"Embedding failed: {e}", "video_uid": video_uid}
    else:
        print("✓ Using existing embeddings")

    # Step 6: Generate logs
    ces_logs = captions_dir / "CES_logs.txt"
    global_summary = captions_dir / "global_summary.txt"
    if not ces_logs.exists() or not global_summary.exists():
        print("⏳ Generating video logs (CES + summary)...")
        try:
            await generate_logs(frames_dir, captions_dir)
            print("✓ Generated logs")
        except Exception as e:
            print(f"❌ Log generation failed: {e}")
            return {"error": f"Log generation failed: {e}", "video_uid": video_uid}
    else:
        print("✓ Using existing logs")

    # Step 7: Answer questions IN PARALLEL
    print(f"\n📝 Answering {len(questions_data)} questions (max {CONCURRENT_QUESTIONS} concurrent)...")

    results = {
        "video_uid": video_uid,
        "n_frames": n_frames,
        "questions": []
    }

    # Create semaphore for rate limiting
    semaphore = asyncio.Semaphore(CONCURRENT_QUESTIONS)

    # Create tasks for all questions
    tasks = []
    for i, q_data in enumerate(questions_data, 1):
        task = answer_single_question(video_dir, q_data, semaphore, i, len(questions_data))
        tasks.append(task)

    # Run all questions in parallel (with rate limiting)
    question_results = await asyncio.gather(*tasks)
    results['questions'] = question_results

    # Calculate accuracy
    correct = 0
    total = 0
    for result_entry in question_results:
        if 'is_correct' in result_entry:
            total += 1
            if result_entry['is_correct']:
                correct += 1

    if total > 0:
        accuracy = correct / total * 100
        results['accuracy'] = accuracy
        results['correct'] = correct
        results['total'] = total
        print(f"\n{'='*40}")
        print(f"Video Accuracy: {correct}/{total} ({accuracy:.1f}%)")
        print(f"{'='*40}")

    # Save results
    video_results_file = results_dir / f"{video_uid}_results.json"
    with open(video_results_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n✓ Saved results to {video_results_file}")

    return results


async def main():
    # Load dataset
    ds = load_hourvideo()
    dev = ds['dev']
    text_questions = dev[~dev['answer_1'].str.contains('.png', na=False)]

    # Get the 10 downloaded video UIDs
    downloaded_uids = [
        '6fd90f8d-7a4d-425d-a812-3268db0b0342',
        '4572b198-2c1c-4920-bcf0-95fcebe12261',
        '93f78437-229d-4824-a8c1-68d9b17e754d',
        '48d7d009-425f-4d1a-a6a9-a4742bd0d9fe',
        '71fbc5bf-7e2a-415d-86bc-3a948742e904',
        '115774b6-534d-444f-b7aa-d1b834eb0ee7',
        '7e512589-aa97-41e8-83d3-af2e83e4fd06',
        'd3a0899e-2093-454c-9f65-30087883193a',
        '41a86310-2cc1-48f9-b5b5-6b495a95fbac',
        'db3f7933-dfa0-4678-9d4f-393b628ded45'
    ]

    # Prepare questions for each video
    video_questions = {}
    for uid in downloaded_uids:
        vid_q = text_questions[text_questions['video_uid'] == uid]
        if len(vid_q) > 0:
            questions_list = []
            for _, row in vid_q.iterrows():
                q_data = {
                    'qid': row['qid'],
                    'question': row['question'],
                    'task': row['task'],
                    'correct_answer': row.get('correct_answer_label'),
                    'duration': row['duration_in_seconds']
                }
                questions_list.append(q_data)
            video_questions[uid] = questions_list

    print(f"\n{'='*80}")
    print(f"STARTING PARALLEL PIPELINE TEST ON 10 DEV VIDEOS")
    print(f"Concurrent questions per video: {CONCURRENT_QUESTIONS}")
    print(f"{'='*80}")
    print(f"Total videos: {len(video_questions)}")
    print(f"Total questions: {sum(len(q) for q in video_questions.values())}")
    print(f"{'='*80}\n")

    # Create results directory
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    # Process each video (sequentially, but questions within each video are parallel)
    video_base_dir = Path("data/video_dirs")
    all_results = []

    for video_uid, questions in video_questions.items():
        result = await process_video(video_uid, questions, video_base_dir, results_dir)
        all_results.append(result)

    # Calculate overall accuracy
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_file = results_dir / f"summary_{timestamp}.json"

    total_questions = 0
    total_correct = 0

    for result in all_results:
        if 'correct' in result:
            total_correct += result['correct']
            total_questions += result['total']

    summary = {
        "timestamp": timestamp,
        "total_videos": len(video_questions),
        "total_questions": total_questions,
        "total_correct": total_correct,
        "overall_accuracy": total_correct / total_questions * 100 if total_questions > 0 else 0,
        "results": all_results,
        "config": {
            "concurrent_questions": CONCURRENT_QUESTIONS
        }
    }

    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*80}")
    print(f"PIPELINE TEST COMPLETE")
    print(f"{'='*80}")
    print(f"Videos processed: {len(video_questions)}")
    print(f"Total questions: {total_questions}")
    print(f"Correct answers: {total_correct}")
    print(f"Overall Accuracy: {total_correct}/{total_questions} ({summary['overall_accuracy']:.1f}%)")
    print(f"\nSummary saved to: {summary_file}")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    asyncio.run(main())
