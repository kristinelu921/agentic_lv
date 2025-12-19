#!/usr/bin/env python3
"""
Quick test script for LongVideoBench pipeline

Tests the pipeline on a single video with a few questions to verify setup.
"""

import asyncio
import json
import sys
from pathlib import Path

# Add parent scripts directory to path
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from run_pipeline import (
    setup_video_directory,
    process_longvideobench_question,
    format_longvideobench_question
)


async def main():
    print("="*80)
    print("LongVideoBench Quick Test")
    print("="*80)

    # Configuration
    dataset_path = input("Enter path to LongVideoBench dataset directory: ").strip()
    output_dir = "./lvb_test_results"

    print(f"\nDataset path: {dataset_path}")
    print(f"Output directory: {output_dir}")

    # Check if dataset exists
    if not Path(dataset_path).exists():
        print(f"\nERROR: Dataset path not found: {dataset_path}")
        return

    # Load annotations
    annotation_file = Path(dataset_path) / "lvb_val.json"
    if not annotation_file.exists():
        print(f"\nERROR: Annotation file not found: {annotation_file}")
        print("Looking for lvb_val.json in the dataset directory")
        return

    print(f"\nLoading annotations from {annotation_file}...")
    with open(annotation_file, 'r') as f:
        annotations = json.load(f)

    if not annotations:
        print("ERROR: No annotations found in file")
        return

    print(f"Loaded {len(annotations)} examples")

    # Test on first video with first 2 questions
    video_ids = list(set(ann.get("video_id") for ann in annotations))
    test_video_id = video_ids[0]

    print(f"\nTesting on video: {test_video_id}")

    # Get first 2 questions for this video
    test_questions = [ann for ann in annotations if ann.get("video_id") == test_video_id][:2]

    print(f"Testing with {len(test_questions)} questions")

    # Setup video directory
    video_path = Path(dataset_path) / "videos" / f"{test_video_id}.mp4"
    subtitle_path = Path(dataset_path) / "subtitles" / f"{test_video_id}.srt"

    if not video_path.exists():
        print(f"\nERROR: Video file not found: {video_path}")
        return

    if not subtitle_path.exists():
        print(f"\nWARNING: Subtitle file not found: {subtitle_path}")
        print("Will proceed without subtitles")

    print("\n" + "="*80)
    print("PHASE 1: Setting up video directory")
    print("="*80)

    vlm_model = "meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8"

    vid_path = await setup_video_directory(
        video_id=test_video_id,
        video_path=str(video_path),
        subtitle_path=str(subtitle_path),
        output_dir=output_dir,
        vlm_model=vlm_model,
        skip_existing=True
    )

    if not vid_path:
        print(f"ERROR: Failed to setup video directory")
        return

    print(f"\nVideo directory ready: {vid_path}")

    # Process questions
    print("\n" + "="*80)
    print("PHASE 2: Processing questions")
    print("="*80)

    llm_model = "deepseek-ai/DeepSeek-V3.1"
    results = []

    for i, question_data in enumerate(test_questions, 1):
        print(f"\n[{i}/{len(test_questions)}] Processing question {question_data.get('question_id')}...")
        print(f"Question: {question_data.get('question')}")

        result = await process_longvideobench_question(
            example=question_data,
            output_dir=output_dir,
            llm_model=llm_model,
            vlm_model=vlm_model,
            use_critic=True
        )

        if result:
            results.append(result)
            print(f"Answer: {result.get('final_prediction')}")
            print(f"Ground truth: {result.get('ground_truth')}")
            print(f"Correct: {result.get('final_correct')}")

    # Print summary
    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)
    print(f"Questions processed: {len(results)}")

    if results:
        correct = sum(1 for r in results if r.get("final_correct"))
        print(f"Correct: {correct}/{len(results)}")
        print(f"Accuracy: {correct/len(results)*100:.1f}%")

        print("\nResults:")
        for r in results:
            print(f"\n  Question ID: {r.get('question_id')}")
            print(f"  Prediction: {r.get('final_prediction')}")
            print(f"  Ground Truth: {r.get('ground_truth')}")
            print(f"  Correct: {r.get('final_correct')}")
            print(f"  Critic Confidence: {r.get('critic_confidence', 'N/A')}")

    print("\n" + "="*80)
    print("Test complete!")
    print(f"Results saved to: {output_dir}")
    print("="*80)


if __name__ == "__main__":
    asyncio.run(main())
