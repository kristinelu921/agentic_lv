#!/usr/bin/env python3
"""Export wrong answers to CSV for analysis in Excel/Sheets."""
import json
import csv
import sys

results_file = sys.argv[1] if len(sys.argv) > 1 else "videomme_30_videos_run/videomme_results.json"
output_csv = results_file.replace('.json', '_wrong_answers.csv')

with open(results_file, 'r') as f:
    results = json.load(f)

wrong = [r for r in results if not r.get('final_correct', True)]

with open(output_csv, 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=[
        'video_id', 'question_id', 'question', 'options',
        'ground_truth', 'os_prediction', 'final_prediction',
        'os_correct', 'final_correct', 'critic_confidence',
        'os_reasoning_preview'
    ])
    writer.writeheader()

    for r in wrong:
        writer.writerow({
            'video_id': r['video_id'],
            'question_id': r['question_id'],
            'question': r['question'],
            'options': ' | '.join(r['options']),
            'ground_truth': r['ground_truth'],
            'os_prediction': r['os_prediction'],
            'final_prediction': r.get('final_prediction', ''),
            'os_correct': r.get('correct', False),
            'final_correct': r.get('final_correct', False),
            'critic_confidence': r.get('critic_confidence', 0),
            'os_reasoning_preview': r['os_reasoning'][:200] + '...'
        })

print(f"Exported {len(wrong)} wrong answers to: {output_csv}")
