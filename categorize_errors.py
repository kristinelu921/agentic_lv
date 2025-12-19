#!/usr/bin/env python3
"""Categorize and analyze error patterns from HourVideo evaluation results."""

import json
import os
from collections import defaultdict
from pathlib import Path

def load_all_results(results_dir):
    """Load all result files from directory."""
    results = []
    results_path = Path(results_dir)

    for file in results_path.glob("*_results.json"):
        with open(file) as f:
            data = json.load(f)
            for q in data.get('questions', []):
                if not q.get('is_correct', False):
                    q['video_uid'] = data.get('video_uid', '')
                    results.append(q)

    return results

def categorize_error(mistake):
    """Categorize the type of error based on reasoning and task."""
    task = mistake.get('task', '')
    reasoning = mistake.get('reasoning', '').lower()
    pred = mistake.get('predicted_answer_letter', '')
    gt = mistake.get('correct_answer_letter', '')
    frames_count = len(mistake.get('frames', []))

    categories = []

    # 1. No evidence / missing frames
    if frames_count == 0:
        categories.append("No frames retrieved")
    elif "not visible" in reasoning or "cannot be determined" in reasoning or "no frames show" in reasoning:
        categories.append("Evidence not found")

    # 2. Spatial reasoning errors
    if 'spatial' in task:
        if "left" in reasoning and "right" in reasoning:
            categories.append("Spatial confusion (left/right)")
        if "behind" in reasoning or "front" in reasoning or "diagonal" in reasoning:
            categories.append("Spatial relationship misinterpretation")

    # 3. Temporal reasoning errors
    if 'temporal' in task:
        if 'duration' in task:
            categories.append("Duration estimation error")
        if 'frequency' in task:
            categories.append("Frequency counting error")
        if 'sequence' in task:
            categories.append("Sequence order error")

    # 4. Navigation errors
    if 'navigation' in task:
        categories.append("Navigation/path finding error")

    # 5. Object identification errors
    if 'perception' in task or 'factual_recall' in task:
        if "no" in reasoning or "absent" in reasoning or "missing" in reasoning:
            categories.append("Object not detected")
        else:
            categories.append("Object misidentification")

    # 6. VLM hallucination / incorrect visual interpretation
    if frames_count > 0:
        if "clearly" in reasoning or "explicitly" in reasoning:
            # Model was confident but still wrong
            categories.append("Confident but incorrect (possible VLM error)")

    # 7. Reasoning/logic errors
    if 'reasoning' in task:
        if 'predictive' in task:
            categories.append("Prediction error")
        if 'causal' in task:
            categories.append("Causal reasoning error")

    # 8. Counting/enumeration errors
    if "how many" in mistake.get('question', '').lower() or "enumerate" in reasoning.lower():
        categories.append("Counting/enumeration error")

    # Default
    if not categories:
        categories.append("Other/unclassified")

    return categories

def analyze_and_report(mistakes):
    """Generate comprehensive error analysis."""
    print(f"\n{'='*80}")
    print(f"ERROR CATEGORIZATION ANALYSIS")
    print(f"{'='*80}\n")
    print(f"Total errors analyzed: {len(mistakes)}\n")

    # Categorize all errors
    category_counts = defaultdict(int)
    task_counts = defaultdict(int)
    category_examples = defaultdict(list)

    for m in mistakes:
        categories = categorize_error(m)
        task = m.get('task', 'unknown')
        task_counts[task] += 1

        for cat in categories:
            category_counts[cat] += 1
            if len(category_examples[cat]) < 2:  # Store up to 2 examples per category
                category_examples[cat].append(m)

    # Print category breakdown
    print("ERROR CATEGORIES (sorted by frequency):")
    print(f"{'-'*80}")
    for cat, count in sorted(category_counts.items(), key=lambda x: -x[1]):
        pct = count / len(mistakes) * 100
        print(f"{cat:50s} {count:4d} ({pct:5.1f}%)")

    # Print task breakdown
    print(f"\n{'='*80}")
    print("ERRORS BY TASK TYPE:")
    print(f"{'-'*80}")
    for task, count in sorted(task_counts.items(), key=lambda x: -x[1]):
        pct = count / len(mistakes) * 100
        print(f"{task:60s} {count:4d} ({pct:5.1f}%)")

    # Print detailed examples for top categories
    print(f"\n{'='*80}")
    print("DETAILED EXAMPLES BY CATEGORY")
    print(f"{'='*80}\n")

    top_categories = sorted(category_counts.items(), key=lambda x: -x[1])[:8]

    for cat, count in top_categories:
        print(f"\n{cat.upper()} ({count} occurrences)")
        print(f"{'-'*80}")

        for i, example in enumerate(category_examples[cat][:2], 1):
            print(f"\nExample {i}:")
            print(f"  Task: {example.get('task', '')}")
            print(f"  Question: {example.get('question', '')[:120]}...")
            print(f"  Predicted: {example.get('predicted_answer_letter', 'N/A')}")
            print(f"  Correct: {example.get('correct_answer_letter', 'N/A')}")
            print(f"  Frames used: {len(example.get('frames', []))}")
            reasoning_preview = example.get('reasoning', '')[:250]
            print(f"  Reasoning: {reasoning_preview}...")
            print()

if __name__ == "__main__":
    results_dir = "/resource/demo/hourvideo/results"
    mistakes = load_all_results(results_dir)

    if not mistakes:
        print("No mistakes found in results directory.")
    else:
        analyze_and_report(mistakes)
