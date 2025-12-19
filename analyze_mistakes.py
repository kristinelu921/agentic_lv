#!/usr/bin/env python3
"""Analyze incorrect answers from HourVideo evaluation results."""

import json
from collections import defaultdict

def analyze_mistakes(results_path):
    with open(results_path) as f:
        data = json.load(f)

    mistakes = []
    correct = 0
    total = 0

    for video_uid, video_data in data.items():
        for item in video_data.get('benchmark_dataset', []):
            total += 1
            gt_answer = item.get('ground_truth_answer_label', '')
            pred_answer = item.get('predicted_answer_label', '')

            is_correct = gt_answer == pred_answer
            if is_correct:
                correct += 1
            else:
                mistakes.append({
                    'video_uid': video_uid,
                    'qid': item.get('qid', ''),
                    'question': item.get('question', ''),
                    'task': item.get('task', ''),
                    'ground_truth': gt_answer,
                    'predicted': pred_answer,
                    'mcq_test': item.get('mcq_test', ''),
                    'reasoning': item.get('reasoning', ''),
                    'frames': item.get('frames', [])
                })

    print(f"Total: {total}")
    print(f"Correct: {correct}")
    print(f"Wrong: {len(mistakes)}")
    print(f"Accuracy: {correct/total*100:.2f}%\n")

    # Categorize by task type
    task_errors = defaultdict(int)
    for m in mistakes:
        task_errors[m['task']] += 1

    print("Errors by task type:")
    for task, count in sorted(task_errors.items(), key=lambda x: -x[1]):
        print(f"  {task}: {count}")

    return mistakes

def print_mistake_details(mistakes, limit=10):
    print(f"\n{'='*80}")
    print(f"First {limit} Mistakes (detailed):")
    print(f"{'='*80}\n")

    for i, m in enumerate(mistakes[:limit], 1):
        print(f"{i}. QID: {m['qid']}")
        print(f"   Video: {m['video_uid'][:8]}...")
        print(f"   Task: {m['task']}")
        print(f"   Question: {m['question']}")
        print(f"   Choices:\n{m['mcq_test']}")
        print(f"   Ground Truth: {m['ground_truth']}")
        print(f"   Predicted: {m['predicted']}")
        print(f"   Frames used: {len(m['frames'])} frames")
        if m['reasoning']:
            reasoning_preview = m['reasoning'][:300] + "..." if len(m['reasoning']) > 300 else m['reasoning']
            print(f"   Reasoning: {reasoning_preview}")
        print(f"   {'-'*76}\n")

if __name__ == "__main__":
    results_path = "/resource/demo/hourvideo/results_dev/dev_results_final_COMPLETE.json"
    mistakes = analyze_mistakes(results_path)
    print_mistake_details(mistakes, limit=15)

    # Save to file for further analysis
    with open('/resource/mistakes_analysis.json', 'w') as f:
        json.dump(mistakes, f, indent=2)
    print(f"\nFull mistakes saved to: /resource/mistakes_analysis.json")
