#!/usr/bin/env python3
"""Analyze reasoning patterns in incorrect answers."""

import json
from pathlib import Path

def analyze_reasoning_patterns(results_dir):
    """Deep dive into reasoning traces."""
    results_path = Path(results_dir)

    mistakes = []
    for file in results_path.glob("*_results.json"):
        with open(file) as f:
            data = json.load(f)
            for q in data.get('questions', []):
                if not q.get('is_correct', False):
                    q['video_uid'] = data.get('video_uid', '')
                    mistakes.append(q)

    print(f"\n{'='*100}")
    print(f"REASONING TRACE ANALYSIS")
    print(f"{'='*100}\n")
    print(f"Analyzing {len(mistakes)} incorrect answers\n")

    # Group by reasoning patterns
    reasoning_patterns = {
        'correct_frames_wrong_interpretation': [],
        'logical_reasoning_sound_but_wrong_conclusion': [],
        'missing_key_evidence': [],
        'conflating_multiple_options': [],
        'overconfident_with_weak_evidence': [],
        'sequence_or_temporal_confusion': [],
        'spatial_left_right_confusion': [],
        'counting_errors': [],
        'ignored_critical_details': []
    }

    for m in mistakes:
        reasoning = m.get('reasoning', '')
        frames = m.get('frames', [])
        task = m.get('task', '')
        question = m.get('question', '')

        # Pattern detection
        if len(frames) > 0 and ('clearly' in reasoning.lower() or 'explicitly' in reasoning.lower()):
            reasoning_patterns['overconfident_with_weak_evidence'].append(m)

        if 'cannot be determined' in reasoning.lower() or 'not visible' in reasoning.lower():
            reasoning_patterns['missing_key_evidence'].append(m)

        if ('left' in reasoning.lower() and 'right' in reasoning.lower()) or 'diagonal' in reasoning.lower():
            reasoning_patterns['spatial_left_right_confusion'].append(m)

        if 'sequence' in task or 'temporal' in task:
            if 'frame' in reasoning.lower() and any(word in reasoning.lower() for word in ['then', 'after', 'before', 'next']):
                reasoning_patterns['sequence_or_temporal_confusion'].append(m)

        if any(word in reasoning.lower() for word in ['both', 'and', 'also', 'in addition']):
            if len(reasoning.split('**')) > 4:  # Multiple options discussed
                reasoning_patterns['conflating_multiple_options'].append(m)

        # Check for logical soundness but wrong conclusion
        if 'therefore' in reasoning.lower() or 'thus' in reasoning.lower() or 'hence' in reasoning.lower():
            if len(frames) > 3:  # Has evidence
                reasoning_patterns['logical_reasoning_sound_but_wrong_conclusion'].append(m)

    return mistakes, reasoning_patterns

def print_reasoning_examples(mistakes, patterns, examples_per_pattern=3):
    """Print detailed reasoning examples for each pattern."""

    for pattern_name, pattern_mistakes in patterns.items():
        if not pattern_mistakes:
            continue

        print(f"\n{'='*100}")
        print(f"PATTERN: {pattern_name.replace('_', ' ').upper()}")
        print(f"{'='*100}")
        print(f"Found {len(pattern_mistakes)} cases\n")

        for i, m in enumerate(pattern_mistakes[:examples_per_pattern], 1):
            print(f"\n{'-'*100}")
            print(f"Example {i}/{min(len(pattern_mistakes), examples_per_pattern)}")
            print(f"{'-'*100}\n")

            print(f"Task: {m.get('task', '')}")
            print(f"Question: {m.get('question', '')}\n")

            print(f"Answer Choices:")
            mcq = m.get('mcq_test', '')
            if mcq:
                for line in mcq.split('\n')[:5]:  # First 5 choices
                    print(f"  {line}")
            print()

            print(f"Predicted: {m.get('predicted_answer_letter', 'N/A')}")
            print(f"Correct:   {m.get('correct_answer_letter', 'N/A')}")
            print(f"Frames used: {len(m.get('frames', []))}")
            print()

            print(f"REASONING TRACE:")
            print(f"{'-'*100}")
            reasoning = m.get('reasoning', '')
            # Print full reasoning with formatting
            print(reasoning)
            print(f"{'-'*100}\n")

            # Analysis
            print(f"ANALYSIS:")
            analyze_single_reasoning(m)
            print()

def analyze_single_reasoning(mistake):
    """Analyze a single reasoning trace."""
    reasoning = mistake.get('reasoning', '')
    frames = mistake.get('frames', [])
    pred = mistake.get('predicted_answer_letter', '')
    correct = mistake.get('correct_answer_letter', '')

    issues = []

    # Check for logical structure
    if 'therefore' in reasoning.lower() or 'thus' in reasoning.lower():
        issues.append("✓ Has logical conclusion structure")
    else:
        issues.append("⚠ Missing clear logical conclusion")

    # Check evidence citation
    if 'frame' in reasoning.lower() and any(f"frame_{i}" in reasoning.lower() or f"frame {i}" in reasoning.lower() for i in range(10000)):
        issues.append("✓ Cites specific frames as evidence")
    else:
        issues.append("⚠ Vague evidence citation")

    # Check for consideration of alternatives
    if reasoning.count('**') > 4 or 'option' in reasoning.lower() or 'choice' in reasoning.lower():
        issues.append("✓ Considers multiple options")
    else:
        issues.append("⚠ May not have fully considered alternatives")

    # Check for hedging vs confidence
    hedge_words = ['likely', 'appears', 'seems', 'suggests', 'may', 'might', 'possibly']
    confident_words = ['clearly', 'definitively', 'explicitly', 'certainly', 'undoubtedly', 'obviously']

    has_hedging = any(word in reasoning.lower() for word in hedge_words)
    has_confidence = any(word in reasoning.lower() for word in confident_words)

    if has_confidence and not has_hedging:
        issues.append(f"⚠ OVERCONFIDENT: Uses words like 'clearly', 'explicitly' but answer is wrong")
    elif has_hedging:
        issues.append("✓ Appropriately hedges claims")

    # Check frame count vs confidence
    if len(frames) < 3 and has_confidence:
        issues.append(f"⚠ HIGH CONFIDENCE WITH WEAK EVIDENCE: Only {len(frames)} frames but very confident")

    # Check for visual description detail
    if 'shows' in reasoning.lower() or 'depicts' in reasoning.lower() or 'visible' in reasoning.lower():
        issues.append("✓ Describes visual content")
    else:
        issues.append("⚠ Lacks detailed visual description")

    for issue in issues:
        print(f"  {issue}")

if __name__ == "__main__":
    results_dir = "/resource/demo/hourvideo/results"
    mistakes, patterns = analyze_reasoning_patterns(results_dir)
    print_reasoning_examples(mistakes, patterns, examples_per_pattern=2)
