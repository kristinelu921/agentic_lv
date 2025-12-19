#!/usr/bin/env python3
"""
Test the demo pipeline on videos from HourVideo dataset.

NOTE: The HourVideo dataset contains questions and metadata, but not the actual
video files. You need to obtain the videos separately from the KAUST source.

For testing purposes, you can:
1. Use videos from scripts/videos/ (LV-Bench dataset) with HourVideo questions
2. Download HourVideo videos separately and place them in a videos/ directory

This script will help you set up and run tests either way.
"""

import argparse
import json
import random
import sys
from pathlib import Path
from load_dataset import load_hourvideo


def select_random_videos(split='samples', n_videos=10, seed=42):
    """
    Select n random videos and their questions from HourVideo dataset.

    Args:
        split: 'samples', 'dev', or 'test'
        n_videos: number of videos to select
        seed: random seed for reproducibility

    Returns:
        dict mapping video_uid to list of questions
    """
    random.seed(seed)

    ds = load_hourvideo()
    data = ds[split]

    # Filter for text-based questions only (exclude image-based navigation)
    text_questions = data[~data['answer_1'].str.contains('.png', na=False)]

    print(f"Total videos with text questions in {split}: {text_questions['video_uid'].nunique()}")
    print(f"Total text questions: {len(text_questions)}")

    # Get unique video IDs
    unique_videos = text_questions['video_uid'].unique()

    # Randomly select n videos
    if len(unique_videos) < n_videos:
        print(f"Warning: Only {len(unique_videos)} videos available, selecting all")
        selected_videos = unique_videos
    else:
        selected_videos = random.sample(list(unique_videos), n_videos)

    # Build result dict
    result = {}
    for video_uid in selected_videos:
        video_questions = text_questions[text_questions['video_uid'] == video_uid]

        questions_list = []
        for _, row in video_questions.iterrows():
            # Build answer choices dict
            answers = {}
            for i in range(1, 6):
                ans = row[f'answer_{i}']
                if str(ans) != 'nan' and ans:
                    answers[chr(64+i)] = ans  # A, B, C, D, E

            question_data = {
                'qid': row['qid'],
                'question': row['question'],
                'task': row['task'],
                'answers': answers,
                'correct_answer': row.get('correct_answer_label', None),
                'duration': row['duration_in_seconds'],
                'timestamps': row['relevant_timestamps']
            }
            questions_list.append(question_data)

        result[video_uid] = {
            'questions': questions_list,
            'video_source': video_questions.iloc[0]['video_source'],
            'device': video_questions.iloc[0]['device'],
            'duration': video_questions.iloc[0]['duration_in_seconds']
        }

    return result


def save_test_config(selected_videos, output_file='test_config.json'):
    """Save selected videos and questions to JSON config file"""
    with open(output_file, 'w') as f:
        json.dump(selected_videos, f, indent=2)
    print(f"\nSaved test configuration to {output_file}")
    print(f"Selected {len(selected_videos)} videos")
    total_questions = sum(len(v['questions']) for v in selected_videos.values())
    print(f"Total questions: {total_questions}")


def main():
    parser = argparse.ArgumentParser(
        description="Select random videos from HourVideo dataset for testing"
    )
    parser.add_argument(
        '--split',
        choices=['samples', 'dev', 'test'],
        default='samples',
        help='Dataset split to use (default: samples)'
    )
    parser.add_argument(
        '--n_videos',
        type=int,
        default=10,
        help='Number of videos to select (default: 10)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed (default: 42)'
    )
    parser.add_argument(
        '--output',
        default='test_config.json',
        help='Output JSON file (default: test_config.json)'
    )

    args = parser.parse_args()

    # Select videos
    selected = select_random_videos(
        split=args.split,
        n_videos=args.n_videos,
        seed=args.seed
    )

    # Print summary
    print("\n" + "="*60)
    print("SELECTED VIDEOS SUMMARY")
    print("="*60)
    for video_uid, data in selected.items():
        print(f"\nVideo: {video_uid}")
        print(f"  Source: {data['video_source']}")
        print(f"  Duration: {data['duration']:.1f} seconds ({data['duration']/60:.1f} minutes)")
        print(f"  Questions: {len(data['questions'])}")
        print(f"  Sample question: {data['questions'][0]['question'][:80]}...")

    # Save config
    save_test_config(selected, args.output)

    print("\n" + "="*60)
    print("NEXT STEPS:")
    print("="*60)
    print("""
1. OBTAIN VIDEOS:
   The HourVideo dataset doesn't include video files. You need to:
   - Download videos from the KAUST source, OR
   - Use existing videos from another dataset for testing

2. PLACE VIDEOS:
   Create a directory structure like:
   videos/
     └── <video_uid>/
         └── video.mp4

3. RUN PIPELINE:
   python run_batch_test.py --config test_config.json --videos_dir videos/

For quick testing with existing videos, you can use videos from scripts/videos/
and adapt the questions.
    """)


if __name__ == "__main__":
    main()
