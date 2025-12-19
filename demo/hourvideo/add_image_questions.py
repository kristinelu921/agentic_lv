#!/usr/bin/env python3
"""
Add missing image-based questions to the results with random answers.
Our pipeline can't handle image-based MCQs, so we add random guesses.
"""

import json
import random
from pathlib import Path
from load_dataset import load_hourvideo

def main():
    # Load dataset
    ds = load_hourvideo()
    dev = ds['dev']

    # Get available videos
    video_base_dir = Path("data/video_dirs")
    available_videos = {p.name for p in video_base_dir.iterdir() if p.is_dir()}

    # Filter dev questions for available videos
    dev_available = dev[dev['video_uid'].isin(available_videos)]

    # Get image questions (answers contain .png)
    image_questions = dev_available[dev_available['answer_1'].str.contains('.png', na=False)]

    print(f"Total image questions to add: {len(image_questions)}")

    # Load our results
    results_file = Path("results_dev/dev_results_final_FIXED.json")
    with open(results_file, 'r') as f:
        results = json.load(f)

    # Group image questions by video
    for video_uid in image_questions['video_uid'].unique():
        vid_image_questions = image_questions[image_questions['video_uid'] == video_uid]

        print(f"\nVideo {video_uid}: {len(vid_image_questions)} image questions")

        # Add each image question to results
        for _, row in vid_image_questions.iterrows():
            # Create entry with random answer
            result_entry = {
                "video_uid": row['video_uid'],
                "qid": row['qid'],
                "question": row['question'],
                "task": row['task'],
                "relevant_timestamps": row.get('relevant_timestamps', 'N/A'),
                "mcq_test": row['mcq_test'],
                "answer_1": row['answer_1'],
                "answer_2": row['answer_2'],
                "answer_3": row['answer_3'],
                "answer_4": row['answer_4'],
                "answer_5": row['answer_5'],
                "predicted_answer_label": random.choice(['A', 'B', 'C', 'D', 'E']),
            }

            # Add to results
            results[video_uid]['benchmark_dataset'].append(result_entry)
            print(f"  Added {row['qid']} → {result_entry['predicted_answer_label']}")

    # Verify counts
    total_now = sum(len(v['benchmark_dataset']) for v in results.values())
    print(f"\n✓ Total questions now: {total_now}")
    print(f"✓ Expected: {len(dev_available)}")

    if total_now == len(dev_available):
        # Save updated results
        output_file = Path("results_dev/dev_results_final_COMPLETE.json")
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)

        print(f"\n✓ Saved complete results to: {output_file}")
    else:
        print(f"\n❌ Count mismatch: {total_now} vs {len(dev_available)}")

if __name__ == "__main__":
    main()
