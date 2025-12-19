#!/usr/bin/env python3
"""
CinePile Error Analysis Tool
Usage: python error_analysis.py
"""

import json
from collections import defaultdict, Counter

# Load main results
with open('/resource/CinePile/results_with_subtitles_final.json') as f:
    data = json.load(f)

errors = [r for r in data['results'] if not r['correct']]
correct = [r for r in data['results'] if r['correct']]

print("="*100)
print("CINEPILE ERROR ANALYSIS")
print("="*100)
print(f"\nTotal: {len(data['results'])} | Correct: {len(correct)} ({len(correct)/len(data['results'])*100:.1f}%) | Errors: {len(errors)} ({len(errors)/len(data['results'])*100:.1f}%)")

# Export errors to CSV for easy viewing
import csv
with open('/resource/CinePile/errors_detailed.csv', 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=['video_id', 'question_id', 'question', 'correct_answer', 'predicted_answer', 'reasoning'])
    writer.writeheader()
    for e in errors:
        try:
            parsed = json.loads(e.get('raw_answer', '{}'))
            reasoning = parsed.get('reasoning', 'N/A')[:500]
        except:
            reasoning = 'Parse error'
        writer.writerow({
            'video_id': e['video_id'],
            'question_id': e['question_id'],
            'question': e['question'][:200],
            'correct_answer': e['correct_answer'],
            'predicted_answer': e.get('predicted_answer', 'None'),
            'reasoning': reasoning
        })

print(f"\n✅ Exported {len(errors)} errors to: /resource/CinePile/errors_detailed.csv")

# Error breakdown by video
print("\n" + "="*100)
print("ERRORS BY VIDEO (sorted by error count)")
print("="*100)
video_errors = Counter(e['video_id'] for e in errors)
for vid, count in video_errors.most_common(15):
    print(f"  {vid}: {count} errors")

# None answer analysis
none_errors = [e for e in errors if e.get('predicted_answer') is None]
print(f"\n⚠️  {len(none_errors)} errors with NO ANSWER (model failed to respond)")

print("\n" + "="*100)
print("FILES CREATED:")
print("="*100)
print("  - /resource/CinePile/errors_detailed.csv (open in spreadsheet)")
print("  - /resource/CinePile/results_with_subtitles_final.json (complete results)")

