#!/usr/bin/env python3
"""
Re-evaluate CinePile with subtitle support enabled.
Saves results to a separate directory for comparison.
"""

import os
import sys
import json
import shutil
import asyncio
from pathlib import Path

# Add CinePile to path
sys.path.insert(0, '/resource/CinePile')

def setup_evaluation():
    """Setup new results directory with subtitle-enabled videos."""

    source_results = Path("/resource/CinePile/CinePile/results")
    new_results = Path("/resource/CinePile/results_with_subtitles")
    new_results.mkdir(exist_ok=True)

    print("Setting up evaluation directory with subtitles...")
    print(f"Source: {source_results}")
    print(f"Target: {new_results}")

    # Get list of videos that have subtitles
    videos_with_subs = []
    for video_dir in sorted(source_results.iterdir()):
        if not video_dir.is_dir():
            continue

        video_id = video_dir.name

        # Check if this video has subtitles
        subtitle_file = video_dir / "subtitles_clean.txt"
        dialogue_file = video_dir / "captions" / "dialogue_transcript.txt"

        if subtitle_file.exists() and dialogue_file.exists():
            videos_with_subs.append(video_id)

    print(f"\nFound {len(videos_with_subs)} videos with subtitles")
    print(f"Videos: {', '.join(videos_with_subs[:10])}...")

    # Copy videos to new directory (using symlinks for efficiency)
    copied = 0
    for video_id in videos_with_subs:
        source_dir = source_results / video_id
        target_dir = new_results / video_id

        if target_dir.exists():
            print(f"  Skip {video_id} (already exists)")
            continue

        # Create symlink instead of copying to save space
        try:
            target_dir.symlink_to(source_dir)
            copied += 1
            print(f"  ✓ Linked {video_id}")
        except Exception as e:
            print(f"  ✗ Failed to link {video_id}: {e}")

    print(f"\nLinked {copied} video directories")
    return videos_with_subs

def prepare_questions_subset(video_ids, output_file):
    """Extract questions only for videos we're testing."""

    questions_file = "/resource/CinePile/CinePile/cinepile_data/cinepile_formatted.json"

    with open(questions_file, 'r') as f:
        all_questions = json.load(f)

    # Filter to only videos we have
    subset_questions = [q for q in all_questions if q.get('video_id') in video_ids]

    print(f"\nFiltered {len(all_questions)} questions down to {len(subset_questions)}")

    with open(output_file, 'w') as f:
        json.dump(subset_questions, f, indent=2)

    print(f"Saved subset questions to: {output_file}")
    return len(subset_questions)

async def run_evaluation():
    """Run the evaluation with subtitle support."""

    print("\n" + "="*80)
    print("CINEPILE EVALUATION WITH SUBTITLES")
    print("="*80)

    # Setup directories
    video_ids = setup_evaluation()

    # Prepare questions
    questions_file = "/resource/CinePile/questions_subset.json"
    num_questions = prepare_questions_subset(video_ids, questions_file)

    print("\n" + "="*80)
    print("CONFIGURATION")
    print("="*80)
    print(f"Videos: {len(video_ids)}")
    print(f"Questions: {num_questions}")
    print(f"Output directory: /resource/CinePile/results_with_subtitles")
    print(f"LLM: deepseek-ai/DeepSeek-V3.1")
    print(f"VLM: meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8")
    print(f"Subtitle support: ENABLED")

    # Import and run the evaluation
    print("\n" + "="*80)
    print("Starting evaluation...")
    print("="*80 + "\n")

    # Change to results directory
    os.chdir("/resource/CinePile")

    # We'll run a simplified version - evaluate each question
    from os_model_tools import Pipeline, query_model_iterative

    # Load questions
    with open(questions_file, 'r') as f:
        questions = json.load(f)

    # Track results
    results = []
    correct = 0
    total = 0

    # Process videos one at a time
    current_video = None

    for i, q in enumerate(questions):
        video_id = q['video_id']
        question_id = q['question_id']

        # Change directory when we switch videos
        if video_id != current_video:
            current_video = video_id
            video_dir = f"/resource/CinePile/results_with_subtitles/{video_id}"

            if not os.path.exists(video_dir):
                print(f"⚠ Skipping {video_id} - directory not found")
                continue

            os.chdir(video_dir)
            print(f"\n{'='*80}")
            print(f"Processing video: {video_id}")
            print(f"{'='*80}")

        # Format question
        question_text = q['question']
        options = q.get('options', [])
        if options:
            question_text += "\n\nOptions:\n"
            for idx, opt in enumerate(options):
                letter = chr(65 + idx)  # A, B, C, D...
                question_text += f"{letter}. {opt}\n"
            question_text += "\nAnswer with a single letter."

        correct_answer = q.get('answer', q.get('correct_answer', ''))

        print(f"\nQuestion {i+1}/{len(questions)}: {question_id}")
        print(f"Q: {question_text[:100]}...")
        print(f"Correct answer: {correct_answer}")

        try:
            # Create fresh pipeline for each question
            model = Pipeline(
                llm_model_name="deepseek-ai/DeepSeek-V3.1",
                vlm_model_name="meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8",
                max_num_iterations=15
            )

            # Run model
            answer = await query_model_iterative(model, question_text)

            # Parse answer
            if isinstance(answer, str):
                # Extract letter from answer
                import re
                match = re.search(r'\b([A-E])\b', answer)
                predicted = match.group(1) if match else answer.strip()
            else:
                predicted = str(answer)

            # Check correctness
            is_correct = predicted == correct_answer
            if is_correct:
                correct += 1
            total += 1

            result = {
                'video_id': video_id,
                'question_id': question_id,
                'question': question_text[:200],
                'correct_answer': correct_answer,
                'predicted_answer': predicted,
                'correct': is_correct,
                'raw_answer': answer
            }
            results.append(result)

            print(f"Predicted: {predicted} | Correct: {correct_answer} | {'✓' if is_correct else '✗'}")
            print(f"Running accuracy: {correct}/{total} = {100*correct/total:.2f}%")

            # Save intermediate results
            if total % 10 == 0:
                with open("/resource/CinePile/results_with_subtitles_partial.json", 'w') as f:
                    json.dump({
                        'results': results,
                        'correct': correct,
                        'total': total,
                        'accuracy': correct/total if total > 0 else 0
                    }, f, indent=2)
                print(f"\n💾 Saved checkpoint at {total} questions")

        except Exception as e:
            print(f"✗ Error on question {question_id}: {e}")
            import traceback
            traceback.print_exc()

            result = {
                'video_id': video_id,
                'question_id': question_id,
                'error': str(e)
            }
            results.append(result)

    # Save final results
    final_results = {
        'total_questions': total,
        'correct': correct,
        'accuracy': correct/total if total > 0 else 0,
        'subtitle_support': True,
        'llm_model': "deepseek-ai/DeepSeek-V3.1",
        'vlm_model': "meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8",
        'results': results
    }

    output_file = "/resource/CinePile/results_with_subtitles_final.json"
    with open(output_file, 'w') as f:
        json.dump(final_results, f, indent=2)

    print("\n" + "="*80)
    print("EVALUATION COMPLETE")
    print("="*80)
    print(f"Total questions: {total}")
    print(f"Correct: {correct}")
    print(f"Accuracy: {100*correct/total:.2f}%")
    print(f"\nResults saved to: {output_file}")

    return final_results

if __name__ == "__main__":
    asyncio.run(run_evaluation())
