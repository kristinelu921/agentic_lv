#!/usr/bin/env python3
"""
Run Q&A evaluation with multiple-choice format enforcement
"""

import asyncio
import json
import sys
import time
from pathlib import Path
from datetime import datetime

# Add parent scripts directory to path
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from os_model import Pipeline as OSPipeline, query_model_iterative_with_retry as os_query


def format_mcq_question(question_text, options):
    """Format question with multiple choice options"""
    formatted = f"{question_text}\n\nOptions:\n"
    for i, opt in enumerate(options):
        letter = chr(65 + i)  # A, B, C, D
        formatted += f"{letter}. {opt}\n"
    formatted += "\nYou must answer with ONLY the letter (A, B, C, or D) of the correct option."
    return formatted


async def evaluate_question(question_data: dict, video_dir: str, llm_model: str, vlm_model: str):
    """Evaluate a single question with MCQ format"""

    video_id = question_data['video_id']
    question_id = question_data['question_id']

    print(f"\n{'='*80}")
    print(f"Video: {video_id} | Question: {question_id}")
    print(f"Q: {question_data['question'][:100]}...")
    print(f"{'='*80}")

    # Format question with options
    mcq_question = format_mcq_question(
        question_data['question'],
        question_data['options']
    )

    # Run OS Model
    print("\n[1/1] Running OS model with MCQ format...")
    os_pipeline = OSPipeline(llm_model, vlm_model)

    # Create a temporary answers file for this question
    vid_path = video_dir
    answers_file = f"{vid_path}/{video_id}_answers_mcq.json"

    try:
        os_result = await os_query(
            model=os_pipeline,
            question=mcq_question,
            uid=question_id,
            vid_path=vid_path,
            output_file=answers_file,
            max_retries=15
        )

        if not os_result:
            print("  ✗ OS model failed")
            return None

        # Extract the answer
        answer = os_result.get('answer', '')

        # Clean up the answer to extract just the letter
        answer_clean = answer.strip().upper()

        # Try to extract A, B, C, or D from the answer
        if answer_clean in ['A', 'B', 'C', 'D']:
            final_answer = answer_clean
        else:
            # Try to find the letter in the answer
            for letter in ['A', 'B', 'C', 'D']:
                if letter in answer_clean[:10]:  # Check first 10 chars
                    final_answer = letter
                    break
            else:
                final_answer = answer_clean[:1] if answer_clean else 'A'

        print(f"  ✓ OS Answer: {final_answer} (raw: {answer[:50]}...)")

        # Compile result
        result = {
            'video_id': video_id,
            'question_id': question_id,
            'question': question_data['question'],
            'options': question_data['options'],
            'ground_truth': question_data.get('answer'),
            'prediction': final_answer,
            'raw_answer': answer,
            'reasoning': os_result.get('reasoning', ''),
            'frames': os_result.get('frames', []),
        }

        # Calculate correctness
        if result['ground_truth']:
            result['correct'] = (result['prediction'] == result['ground_truth'])
            print(f"  Ground truth: {result['ground_truth']}")
            print(f"  Correct: {result['correct']}")

        return result

    except Exception as e:
        print(f"  ✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return None


async def main():
    print("="*80)
    print("LongVideoBench Q&A Evaluation - Multiple Choice Format")
    print("="*80)

    # Load questions
    with open('/resource/longvideobench_200q.json') as f:
        data = json.load(f)

    questions = data['questions']

    # Find processed videos
    results_dir = "/resource/longvideobench_results"
    processed = set()

    for video_dir in Path(results_dir).iterdir():
        if not video_dir.is_dir():
            continue

        # Check if video is fully processed
        embeddings = video_dir / "captions" / "frame_captions_enriched_embeddings.jsonl"
        ces_logs = video_dir / "captions" / "CES_logs.txt"
        summary = video_dir / "captions" / "global_summary.txt"

        if embeddings.exists() and ces_logs.exists() and summary.exists():
            processed.add(video_dir.name)

    print(f"\nProcessed videos: {len(processed)}")

    # Filter questions
    eval_questions = [q for q in questions if q['video_id'] in processed]
    print(f"Questions to evaluate: {len(eval_questions)}\n")

    # Models
    llm_model = "deepseek-ai/DeepSeek-V3.1"
    vlm_model = "meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8"

    results = []
    start_time = time.time()

    for i, q in enumerate(eval_questions, 1):
        print(f"\n{'#'*80}")
        print(f"Progress: {i}/{len(eval_questions)}")
        print(f"{'#'*80}")

        video_dir = str(Path(results_dir) / q['video_id'])

        try:
            result = await evaluate_question(q, video_dir, llm_model, vlm_model)
            if result:
                results.append(result)

                # Save intermediate results every 10 questions
                if i % 10 == 0:
                    with open(f'{results_dir}/eval_mcq_progress.json', 'w') as f:
                        json.dump({
                            'completed': len(results),
                            'total': len(eval_questions),
                            'results': results
                        }, f, indent=2)

        except Exception as e:
            print(f"\n✗ Error evaluating {q['video_id']}/{q['question_id']}: {e}")
            import traceback
            traceback.print_exc()

    # Calculate final metrics
    total_time = time.time() - start_time
    correct = sum(1 for r in results if r.get('correct'))
    total_with_gt = sum(1 for r in results if r.get('ground_truth'))

    # Category breakdown
    category_stats = {}
    for r in results:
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

    metrics = {
        'total_questions': len(results),
        'total_with_ground_truth': total_with_gt,
        'correct': correct,
        'accuracy': (correct / total_with_gt * 100) if total_with_gt > 0 else 0,
        'total_time_seconds': total_time,
        'avg_time_per_question': total_time / len(results) if results else 0,
        'category_breakdown': category_stats
    }

    # Save final results
    final_output = {
        'metadata': {
            'timestamp': datetime.now().isoformat(),
            'llm_model': llm_model,
            'vlm_model': vlm_model,
            'evaluated_questions': len(results),
            'processed_videos': len(processed)
        },
        'metrics': metrics,
        'results': results
    }

    output_file = f'{results_dir}/qa_evaluation_mcq_results.json'
    with open(output_file, 'w') as f:
        json.dump(final_output, f, indent=2)

    # Print summary
    print(f"\n{'='*80}")
    print("EVALUATION COMPLETE")
    print(f"{'='*80}")
    print(f"Questions evaluated: {len(results)}/{len(eval_questions)}")
    print(f"Accuracy: {metrics['accuracy']:.1f}% ({correct}/{total_with_gt})")
    print(f"Total time: {total_time/60:.1f} minutes")
    print(f"Avg time per question: {metrics['avg_time_per_question']:.1f}s")
    print(f"\nCategory Breakdown:")
    for cat, stats in sorted(category_stats.items()):
        print(f"  {cat}: {stats['accuracy']:.1f}% ({stats['correct']}/{stats['total']})")
    print(f"\nResults saved to: {output_file}")
    print(f"{'='*80}")


if __name__ == "__main__":
    asyncio.run(main())
