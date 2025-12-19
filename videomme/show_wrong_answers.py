#!/usr/bin/env python3
"""
Show wrong answers from VideoMME results.

Usage:
    python show_wrong_answers.py [results_file]
"""

import json
import sys
from pathlib import Path

def show_wrong_answers(results_file, show_os_wrong=True, show_final_wrong=True):
    """Display wrong answers from VideoMME results."""

    with open(results_file, 'r') as f:
        results = json.load(f)

    print(f"\n{'='*80}")
    print(f"VideoMME Wrong Answers Analysis")
    print(f"{'='*80}\n")
    print(f"Total questions: {len(results)}")

    # Filter wrong answers
    os_wrong = [r for r in results if not r.get('correct', True)]
    final_wrong = [r for r in results if not r.get('final_correct', True)]

    print(f"OS Model wrong: {len(os_wrong)}")
    print(f"Final wrong (after critic): {len(final_wrong)}")
    print(f"Critic fixed: {len(os_wrong) - len(final_wrong)}")

    # Show OS Model wrong answers
    if show_os_wrong and os_wrong:
        print(f"\n{'='*80}")
        print(f"OS MODEL WRONG ANSWERS ({len(os_wrong)} total)")
        print(f"{'='*80}\n")

        for i, result in enumerate(os_wrong, 1):
            print(f"{i}. Video {result['video_id']} - Question {result['question_id']}")
            print(f"   Q: {result['question']}")
            print(f"   Ground Truth: {result['ground_truth']}")
            print(f"   OS Prediction: {result['os_prediction']} ❌")
            if result.get('final_prediction') and result['final_prediction'] != result['os_prediction']:
                print(f"   Final Prediction: {result['final_prediction']} {'✅' if result.get('final_correct') else '❌'}")
            print(f"   OS Reasoning: {result['os_reasoning'][:200]}...")
            print()

    # Show final wrong answers
    if show_final_wrong and final_wrong:
        print(f"\n{'='*80}")
        print(f"FINAL WRONG ANSWERS (after critic) ({len(final_wrong)} total)")
        print(f"{'='*80}\n")

        for i, result in enumerate(final_wrong, 1):
            print(f"{i}. Video {result['video_id']} - Question {result['question_id']}")
            print(f"   Q: {result['question']}")
            print(f"   Options: {', '.join(result['options'])}")
            print(f"   Ground Truth: {result['ground_truth']}")
            print(f"   OS Prediction: {result['os_prediction']}")
            print(f"   Final Prediction: {result.get('final_prediction', 'N/A')} ❌")

            # Show reasoning
            if result.get('re_eval_reasoning'):
                print(f"   Re-eval Reasoning: {result['re_eval_reasoning'][:200]}...")
            else:
                print(f"   OS Reasoning: {result['os_reasoning'][:200]}...")

            # Show frames used
            if result.get('os_frames'):
                print(f"   Evidence Frames: {len(result['os_frames'])} frames")
            print()

def export_wrong_to_csv(results_file, output_csv):
    """Export wrong answers to CSV for analysis."""
    import csv

    with open(results_file, 'r') as f:
        results = json.load(f)

    final_wrong = [r for r in results if not r.get('final_correct', True)]

    with open(output_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'video_id', 'question_id', 'question',
            'ground_truth', 'os_prediction', 'final_prediction',
            'correct', 'final_correct', 'critic_confidence'
        ])
        writer.writeheader()

        for r in final_wrong:
            writer.writerow({
                'video_id': r['video_id'],
                'question_id': r['question_id'],
                'question': r['question'],
                'ground_truth': r['ground_truth'],
                'os_prediction': r['os_prediction'],
                'final_prediction': r.get('final_prediction', ''),
                'correct': r.get('correct', False),
                'final_correct': r.get('final_correct', False),
                'critic_confidence': r.get('critic_confidence', 0)
            })

    print(f"\nExported {len(final_wrong)} wrong answers to {output_csv}")

if __name__ == "__main__":
    # Default to the 30-video run results
    default_file = "videomme_30_videos_run/videomme_results.json"

    if len(sys.argv) > 1:
        results_file = sys.argv[1]
    elif Path(default_file).exists():
        results_file = default_file
    else:
        print("Usage: python show_wrong_answers.py [results_file]")
        print(f"\nSearching for results files...")
        results_files = list(Path('.').rglob('*results.json'))
        if results_files:
            print("\nFound:")
            for f in results_files:
                print(f"  - {f}")
            results_file = str(results_files[0])
            print(f"\nUsing: {results_file}")
        else:
            print("No results files found!")
            sys.exit(1)

    show_wrong_answers(results_file)

    # Optional: Export to CSV
    export_csv = input("\nExport wrong answers to CSV? (y/n): ").strip().lower()
    if export_csv == 'y':
        csv_file = results_file.replace('.json', '_wrong.csv')
        export_wrong_to_csv(results_file, csv_file)
