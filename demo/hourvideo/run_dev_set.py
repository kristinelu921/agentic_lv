#!/usr/bin/env python3
"""
Run the MC pipeline on full dev split for all downloaded videos.
Output results in the required JSON format.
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
CONCURRENT_QUESTIONS = 5
# How many videos to process (set to None to process all)
MAX_VIDEOS = None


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

            # Build result entry with all dataset fields
            result_entry = {
                "video_uid": q_data['video_uid'],
                "qid": q_data['qid'],
                "question": q_data['question'],
                "task": q_data['task'],
                "relevant_timestamps": q_data.get('relevant_timestamps', 'N/A'),
                "mcq_test": q_data['mcq_test'],
                "answer_1": q_data['answer_1'],
                "answer_2": q_data['answer_2'],
                "answer_3": q_data['answer_3'],
                "answer_4": q_data['answer_4'],
                "answer_5": q_data['answer_5'],
                "predicted_answer_label": predicted_letter,
            }

            print(f"[{question_num}/{total_questions}] ✓ Predicted: {predicted_letter}")

            return result_entry

        except Exception as e:
            print(f"[{question_num}/{total_questions}] ❌ Error: {e}")
            import traceback
            traceback.print_exc()
            return {
                "video_uid": q_data['video_uid'],
                "qid": q_data['qid'],
                "question": q_data['question'],
                "task": q_data['task'],
                "relevant_timestamps": q_data.get('relevant_timestamps', 'N/A'),
                "mcq_test": q_data['mcq_test'],
                "answer_1": q_data['answer_1'],
                "answer_2": q_data['answer_2'],
                "answer_3": q_data['answer_3'],
                "answer_4": q_data['answer_4'],
                "answer_5": q_data['answer_5'],
                "predicted_answer_label": None,
                "error": str(e)
            }


async def process_video(video_uid, questions_data, video_base_dir, video_metadata):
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
        return {
            "video_metadata": video_metadata,
            "benchmark_dataset": [],
            "error": str(e)
        }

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
                return {
                    "video_metadata": video_metadata,
                    "benchmark_dataset": [],
                    "error": f"Frame extraction failed: {e2}"
                }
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
            return {
                "video_metadata": video_metadata,
                "benchmark_dataset": [],
                "error": f"Caption generation failed: {e}"
            }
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
            return {
                "video_metadata": video_metadata,
                "benchmark_dataset": [],
                "error": f"Sorting failed: {e}"
            }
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
            return {
                "video_metadata": video_metadata,
                "benchmark_dataset": [],
                "error": f"Embedding failed: {e}"
            }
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
            return {
                "video_metadata": video_metadata,
                "benchmark_dataset": [],
                "error": f"Log generation failed: {e}"
            }
    else:
        print("✓ Using existing logs")

    # Step 7: Answer questions IN PARALLEL
    print(f"\n📝 Answering {len(questions_data)} questions (max {CONCURRENT_QUESTIONS} concurrent)...")

    # Create semaphore for rate limiting
    semaphore = asyncio.Semaphore(CONCURRENT_QUESTIONS)

    # Create tasks for all questions
    tasks = []
    for i, q_data in enumerate(questions_data, 1):
        task = answer_single_question(video_dir, video_id, q_data, semaphore, i, len(questions_data))
        tasks.append(task)

    # Run all questions in parallel (with rate limiting)
    question_results = await asyncio.gather(*tasks)

    print(f"\n✓ Completed {len(question_results)} questions for video {video_uid}")

    return {
        "video_metadata": video_metadata,
        "benchmark_dataset": question_results
    }


async def main():
    # Load dataset
    ds = load_hourvideo()
    dev = ds['dev']
    text_questions = dev[~dev['answer_1'].str.contains('.png', na=False)]

    # Get available videos
    video_base_dir = Path("data/video_dirs")
    available_videos = {p.name for p in video_base_dir.iterdir() if p.is_dir()}

    # Filter dev questions for available videos
    dev_available = text_questions[text_questions['video_uid'].isin(available_videos)]

    # Group questions by video
    videos_with_questions = {}
    for video_uid in sorted(dev_available['video_uid'].unique()):
        vid_questions = dev_available[dev_available['video_uid'] == video_uid]

        # Prepare questions list
        questions_list = []
        for _, row in vid_questions.iterrows():
            q_data = {
                'video_uid': row['video_uid'],
                'qid': row['qid'],
                'question': row['question'],
                'mcq_test': row['mcq_test'],
                'task': row['task'],
                'relevant_timestamps': row.get('relevant_timestamps', 'N/A'),
                'answer_1': row['answer_1'],
                'answer_2': row['answer_2'],
                'answer_3': row['answer_3'],
                'answer_4': row['answer_4'],
                'answer_5': row['answer_5'],
                'duration': row['duration_in_seconds']
            }
            questions_list.append(q_data)

        # Get video metadata from first row
        first_row = vid_questions.iloc[0]
        video_metadata = {
            "duration_in_seconds": float(first_row['duration_in_seconds']),
            "scenarios": first_row.get('scenarios', ''),
            "video_source": first_row.get('video_source', ''),
            "device": first_row.get('device', '')
        }

        videos_with_questions[video_uid] = {
            'questions': questions_list,
            'metadata': video_metadata
        }

    # Limit number of videos if specified
    if MAX_VIDEOS:
        video_uids = sorted(list(videos_with_questions.keys()))[:MAX_VIDEOS]
        videos_with_questions = {vid: videos_with_questions[vid] for vid in video_uids}

    total_questions = sum(len(v['questions']) for v in videos_with_questions.values())

    print(f"\n{'='*80}")
    print(f"STARTING MC PIPELINE ON FULL DEV SPLIT")
    print(f"Concurrent questions per video: {CONCURRENT_QUESTIONS}")
    print(f"{'='*80}")
    print(f"Videos to process: {len(videos_with_questions)}")
    print(f"Total questions: {total_questions}")
    print(f"{'='*80}\n")

    # Create results directory
    results_dir = Path("results_dev")
    results_dir.mkdir(exist_ok=True)

    # Load existing results to resume from where we left off
    final_results = {}
    existing_files = sorted(results_dir.glob("dev_results_partial_*.json"), key=lambda p: p.stat().st_mtime)
    if existing_files:
        latest_file = existing_files[-1]
        print(f"📂 Found existing results: {latest_file.name}")
        with open(latest_file, 'r') as f:
            final_results = json.load(f)
        print(f"✓ Loaded {len(final_results)} completed videos")
        print(f"   Resuming from video {len(final_results) + 1}/{len(videos_with_questions)}\n")

    completed_videos = len(final_results)

    for video_uid, video_data in videos_with_questions.items():
        # Skip already-completed videos
        if video_uid in final_results:
            print(f"⏭️  Skipping video {video_uid} (already completed)")
            continue

        completed_videos += 1
        print(f"\n\n{'#'*80}")
        print(f"VIDEO {completed_videos}/{len(videos_with_questions)}")
        print(f"{'#'*80}\n")

        result = await process_video(
            video_uid,
            video_data['questions'],
            video_base_dir,
            video_data['metadata']
        )

        final_results[video_uid] = result

        # Save intermediate results after each video
        intermediate_file = results_dir / f"dev_results_partial_{completed_videos}videos.json"
        with open(intermediate_file, 'w') as f:
            json.dump(final_results, f, indent=2)
        print(f"\n✓ Saved intermediate results to {intermediate_file}")

    # Save final results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    final_file = results_dir / f"dev_results_final_{timestamp}.json"

    with open(final_file, 'w') as f:
        json.dump(final_results, f, indent=2)

    print(f"\n{'='*80}")
    print(f"PIPELINE DEV SPLIT COMPLETE")
    print(f"{'='*80}")
    print(f"Videos processed: {len(final_results)}")
    print(f"Total questions: {total_questions}")
    print(f"\nFinal results saved to: {final_file}")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    asyncio.run(main())
