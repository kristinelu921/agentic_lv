#!/usr/bin/env python3
"""
Run the MC pipeline on samples split (with ground truth) for testing.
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
from one_question import run_one_question
from load_dataset import load_hourvideo


# Semaphore to limit concurrent API calls
CONCURRENT_QUESTIONS = 2


def extract_answer_letter(answer_text):
    """Extract answer letter (A-E) from model response."""
    if not answer_text or not isinstance(answer_text, str):
        return None

    answer_text = answer_text.strip().upper()

    # Check if it's just a letter
    if answer_text in ['A', 'B', 'C', 'D', 'E']:
        return answer_text

    # Check if it starts with a letter
    if answer_text and answer_text[0] in ['A', 'B', 'C', 'D', 'E']:
        return answer_text[0]

    return None


async def answer_single_question(video_dir, video_id, q_data, semaphore, question_num, total_questions):
    """Answer a single question with rate limiting"""
    async with semaphore:
        print(f"\n[{question_num}/{total_questions}] Starting: {q_data['question'][:80]}...")

        try:
            # Pass the MCQ-formatted question
            answer_result = await run_one_question(
                str(video_dir.parent),  # vid_dir (parent of video_id folder)
                q_data['mcq_test'],     # MCQ-formatted question with choices
                video_id=video_id,
                uid=q_data['qid'],
            )

            # Extract the final answer from critic_re_evaluation
            final_answer = answer_result.get('critic_re_evaluation', {})
            if not isinstance(final_answer, dict):
                final_answer = {}

            predicted_letter = extract_answer_letter(final_answer.get('answer'))
            correct_letter = q_data.get('correct_answer_label')

            result_entry = {
                "qid": q_data['qid'],
                "question": q_data['question'],
                "predicted_answer_letter": predicted_letter,
                "predicted_answer_full": final_answer.get('answer'),
                "reasoning": final_answer.get('reasoning'),
                "frames": final_answer.get('evidence_frame_numbers', []),
                "correct_answer_letter": correct_letter,
                "task": q_data['task'],
            }

            # Check correctness
            if correct_letter:
                is_correct = predicted_letter == correct_letter
                result_entry['is_correct'] = is_correct
                status = '✓' if is_correct else '✗'
                print(f"[{question_num}/{total_questions}] {status} Predicted: {predicted_letter} | Correct: {correct_letter}")
            else:
                print(f"[{question_num}/{total_questions}] ✓ Predicted: {predicted_letter}")

            return result_entry

        except Exception as e:
            print(f"[{question_num}/{total_questions}] ❌ Error: {e}")
            import traceback
            traceback.print_exc()
            return {
                "qid": q_data['qid'],
                "question": q_data['question'],
                "error": str(e)
            }


async def process_video(video_uid, questions_data, video_base_dir, results_dir):
    """Process one video with all its questions (parallelized)"""

    video_dir = Path(video_base_dir) / video_uid
    video_id = video_uid  # Use video_uid as video_id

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
        task = answer_single_question(video_dir, video_id, q_data, semaphore, i, len(questions_data))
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
    samples = ds['samples']
    text_questions = samples[~samples['answer_1'].str.contains('.png', na=False)]

    # Get video with samples questions
    video_uid = '6fd90f8d-7a4d-425d-a812-3268db0b0342'

    # Prepare questions for the video
    vid_q = text_questions[text_questions['video_uid'] == video_uid]
    questions_list = []
    for _, row in vid_q.iterrows():
        q_data = {
            'qid': row['qid'],
            'question': row['question'],
            'mcq_test': row['mcq_test'],
            'task': row['task'],
            'correct_answer_label': row.get('correct_answer_label'),
            'duration': row['duration_in_seconds']
        }
        questions_list.append(q_data)

    print(f"\n{'='*80}")
    print(f"STARTING MC PIPELINE TEST ON SAMPLES SPLIT")
    print(f"Concurrent questions per video: {CONCURRENT_QUESTIONS}")
    print(f"{'='*80}")
    print(f"Video: {video_uid}")
    print(f"Total questions: {len(questions_list)}")
    print(f"{'='*80}\n")

    # Create results directory
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    # Process the video
    video_base_dir = Path("data/video_dirs")
    result = await process_video(video_uid, questions_list, video_base_dir, results_dir)

    # Save summary
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_file = results_dir / f"summary_{timestamp}.json"

    summary = {
        "timestamp": timestamp,
        "split": "samples",
        "total_questions": result.get('total', 0),
        "total_correct": result.get('correct', 0),
        "accuracy": result.get('accuracy', 0),
        "result": result,
        "config": {
            "concurrent_questions": CONCURRENT_QUESTIONS
        }
    }

    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*80}")
    print(f"PIPELINE TEST COMPLETE")
    print(f"{'='*80}")
    print(f"Total questions: {summary['total_questions']}")
    print(f"Correct answers: {summary['total_correct']}")
    print(f"Accuracy: {summary['accuracy']:.1f}%")
    print(f"\nSummary saved to: {summary_file}")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    asyncio.run(main())
