#!/usr/bin/env python3
"""
Example: Process a single LongVideoBench video with custom questions

This script shows how to use the LongVideoBench pipeline on a single video
without requiring the full dataset structure.
"""

import asyncio
import json
import sys
from pathlib import Path

# Add parent scripts directory to path
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from run_pipeline import (
    setup_video_directory,
    process_longvideobench_question
)


async def process_single_video(
    video_path: str,
    subtitle_path: str,
    questions: list,
    output_dir: str = "./single_video_results"
):
    """
    Process a single video with custom questions.

    Args:
        video_path: Path to video file (.mp4)
        subtitle_path: Path to subtitle file (.srt) - can be empty string if no subtitles
        questions: List of question dicts with keys: question_id, question, options, answer (optional)
        output_dir: Output directory
    """
    # Generate video ID from filename
    video_id = Path(video_path).stem

    print("="*80)
    print(f"Processing video: {video_id}")
    print("="*80)

    # Step 1: Setup video directory
    print("\nSetting up video directory...")
    vid_path = await setup_video_directory(
        video_id=video_id,
        video_path=video_path,
        subtitle_path=subtitle_path if subtitle_path else "",
        output_dir=output_dir,
        vlm_model="meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8",
        skip_existing=True
    )

    if not vid_path:
        print("ERROR: Failed to setup video directory")
        return []

    print(f"Video directory ready: {vid_path}")

    # Step 2: Process questions
    print("\nProcessing questions...")
    results = []

    for i, q in enumerate(questions, 1):
        print(f"\n[{i}/{len(questions)}] Question: {q['question']}")

        # Add video_id if not present
        q["video_id"] = video_id

        result = await process_longvideobench_question(
            example=q,
            output_dir=output_dir,
            llm_model="deepseek-ai/DeepSeek-V3.1",
            vlm_model="meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8",
            use_critic=True
        )

        if result:
            results.append(result)
            print(f"Answer: {result['final_prediction']}")
            if result.get('ground_truth'):
                print(f"Ground truth: {result['ground_truth']}")
                print(f"Correct: {result['final_correct']}")

    # Print summary
    print("\n" + "="*80)
    print("RESULTS")
    print("="*80)

    for r in results:
        print(f"\nQuestion {r['question_id']}: {r['question']}")
        print(f"Options: {r['options']}")
        print(f"Answer: {r['final_prediction']}")
        print(f"Reasoning: {r['os_reasoning'][:200]}...")
        print(f"Evidence frames: {r['os_frames'][:3]}")

    # Save results
    results_file = Path(output_dir) / f"{video_id}_results.json"
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to: {results_file}")

    return results


async def main():
    """Example usage"""

    # Example configuration
    video_path = "/path/to/your/video.mp4"
    subtitle_path = "/path/to/your/subtitles.srt"  # Optional

    # Example questions
    questions = [
        {
            "question_id": "q1",
            "question": "What is the main topic discussed in the video?",
            "options": [
                "Technology",
                "Sports",
                "Cooking",
                "Travel"
            ],
            "answer": "A",  # Optional ground truth
            "category": "content_understanding"
        },
        {
            "question_id": "q2",
            "question": "What color shirt is the person wearing at the beginning?",
            "options": [
                "Red",
                "Blue",
                "Green",
                "Black"
            ],
            "category": "visual_recognition"
        }
    ]

    # Check if paths need to be provided
    if not Path(video_path).exists():
        print("Please edit example_single_video.py and set:")
        print("  - video_path: path to your video file")
        print("  - subtitle_path: path to subtitle file (optional)")
        print("  - questions: list of questions to ask")
        return

    # Process video
    results = await process_single_video(
        video_path=video_path,
        subtitle_path=subtitle_path,
        questions=questions,
        output_dir="./my_video_results"
    )

    print(f"\nProcessed {len(results)} questions successfully!")


if __name__ == "__main__":
    # Quick usage check
    if len(sys.argv) > 1:
        print("Usage: python example_single_video.py")
        print("\nEdit the script to set your video path and questions.")
        print("See the main() function for an example.")
    else:
        asyncio.run(main())
