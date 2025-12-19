#!/usr/bin/env python3
"""
Quick script to filter and display wrong answers from VideoMME results.
"""
import json
import sys

results_file = sys.argv[1] if len(sys.argv) > 1 else "videomme_30_videos_run/videomme_results.json"

with open(results_file, 'r') as f:
    results = json.load(f)

# Filter for wrong answers
final_wrong = [r for r in results if not r.get('final_correct', True)]

print(f"\n{'='*80}")
print(f"Wrong Answers: {len(final_wrong)} out of {len(results)} ({len(final_wrong)/len(results)*100:.1f}%)")
print(f"{'='*80}\n")

for i, r in enumerate(final_wrong, 1):
    print(f"{i}. {r['question_id']}: {r['question'][:80]}...")
    print(f"   ✓ Ground Truth: {r['ground_truth']}")
    print(f"   ✗ Predicted: {r.get('final_prediction', r['os_prediction'])}\n")
