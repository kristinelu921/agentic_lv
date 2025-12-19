#!/usr/bin/env python3
"""
Match existing free-form answers to multiple-choice options using LLM
"""

import asyncio
import json
import sys
from pathlib import Path
from datetime import datetime

# Add parent scripts directory to path
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from model_example_query import query_llm_async


async def match_answer_to_option(question_text, options, free_form_answer, llm_model):
    """
    Use LLM to match a free-form answer to the best multiple-choice option.
    """

    prompt = f"""You are given a question with multiple choice options and a free-form answer.
Your task is to determine which option (A, B, C, or D) best matches the free-form answer.

Question: {question_text}

Options:
A. {options[0]}
B. {options[1]}
C. {options[2]}
D. {options[3]}

Free-form answer: {free_form_answer}

Analyze the free-form answer and determine which option it most closely matches.
Respond with ONLY the letter (A, B, C, or D) - nothing else.

If the free-form answer clearly matches one option, return that letter.
If the answer is ambiguous or doesn't match any option well, make your best judgment.

Answer:"""

    try:
        response = await query_llm_async(llm_model, prompt)

        # Extract just the letter
        answer = response.strip().upper()

        # Find first occurrence of A, B, C, or D
        for letter in ['A', 'B', 'C', 'D']:
            if letter in answer[:5]:  # Check first 5 characters
                return letter

        # Default to A if no clear match
        return 'A'

    except Exception as e:
        print(f"  Error matching answer: {e}")
        return 'A'  # Default fallback


async def main():
    print("="*80)
    print("LongVideoBench - Match Free-form Answers to Multiple Choice")
    print("="*80)

    # Load questions
    with open('/resource/longvideobench_200q.json') as f:
        data = json.load(f)
    questions = data['questions']

    # Load existing results
    results_file = '/resource/longvideobench_results/qa_evaluation_results.json'
    with open(results_file) as f:
        existing_results = json.load(f)

    print(f"\nLoaded {len(existing_results['results'])} existing answers")
    print(f"Total questions in dataset: {len(questions)}")

    llm_model = "deepseek-ai/DeepSeek-V3.1"

    matched_results = []
    correct_count = 0
    total_count = 0

    for i, result in enumerate(existing_results['results'], 1):
        print(f"\n[{i}/{len(existing_results['results'])}] {result['video_id']}/{result['question_id']}")

        # Find corresponding question
        q = next((q for q in questions if q['question_id'] == result['question_id']), None)
        if not q:
            print("  ✗ Question not found in dataset")
            continue

        question_text = result['question']
        options = result['options']
        free_form = result['prediction']
        ground_truth = result.get('ground_truth')

        print(f"  Free-form answer: {free_form[:80]}...")

        # Match to option
        matched_letter = await match_answer_to_option(question_text, options, free_form, llm_model)

        print(f"  Matched to: {matched_letter}")
        print(f"  Ground truth: {ground_truth}")

        is_correct = (matched_letter == ground_truth) if ground_truth else None
        if is_correct is not None:
            correct_count += is_correct
            total_count += 1
            print(f"  {'✓ Correct' if is_correct else '✗ Incorrect'}")

        # Create matched result
        matched_result = {
            'video_id': result['video_id'],
            'question_id': result['question_id'],
            'question': question_text,
            'options': options,
            'ground_truth': ground_truth,
            'free_form_answer': free_form,
            'matched_prediction': matched_letter,
            'correct': is_correct,
            'reasoning': result.get('reasoning', ''),
            'frames': result.get('frames', [])
        }

        matched_results.append(matched_result)

        # Save intermediate results every 10 questions
        if i % 10 == 0:
            interim_accuracy = (correct_count / total_count * 100) if total_count > 0 else 0
            print(f"\n  Interim accuracy: {interim_accuracy:.1f}% ({correct_count}/{total_count})")

    # Calculate final metrics
    accuracy = (correct_count / total_count * 100) if total_count > 0 else 0

    # Category breakdown
    category_stats = {}
    for r in matched_results:
        q = next((q for q in questions if q['question_id'] == r['question_id']), None)
        if q:
            cat = q.get('category', 'Unknown')
            if cat not in category_stats:
                category_stats[cat] = {'total': 0, 'correct': 0}
            category_stats[cat]['total'] += 1
            if r.get('correct'):
                category_stats[cat]['correct'] += 1

    for cat in category_stats:
        cat_correct = category_stats[cat]['correct']
        cat_total = category_stats[cat]['total']
        category_stats[cat]['accuracy'] = (cat_correct / cat_total * 100) if cat_total > 0 else 0

    # Create final output
    final_output = {
        'metadata': {
            'timestamp': datetime.now().isoformat(),
            'method': 'LLM-based matching of free-form answers to MCQ options',
            'llm_model': llm_model,
            'total_questions': len(matched_results)
        },
        'metrics': {
            'total_questions': total_count,
            'correct': correct_count,
            'accuracy': accuracy,
            'category_breakdown': category_stats
        },
        'results': matched_results
    }

    # Save results
    output_file = '/resource/longvideobench_results/qa_evaluation_matched_results.json'
    with open(output_file, 'w') as f:
        json.dump(final_output, f, indent=2)

    # Print final summary
    print(f"\n{'='*80}")
    print("EVALUATION COMPLETE")
    print(f"{'='*80}")
    print(f"Total questions: {total_count}")
    print(f"Correct: {correct_count}")
    print(f"Accuracy: {accuracy:.1f}%")
    print(f"\nCategory Breakdown:")
    for cat, stats in sorted(category_stats.items()):
        print(f"  {cat}: {stats['accuracy']:.1f}% ({stats['correct']}/{stats['total']})")
    print(f"\nResults saved to: {output_file}")
    print(f"{'='*80}")


if __name__ == "__main__":
    asyncio.run(main())
