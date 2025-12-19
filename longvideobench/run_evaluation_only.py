#!/usr/bin/env python3
"""
Run evaluation only on already-processed videos with enriched embeddings.
"""

import asyncio
import json
import os
import sys
import time
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from lvb_os_model import LVBPipeline as OSPipeline, query_model_iterative_with_retry as os_query


async def evaluate_question(question_data: dict, video_dir: str, llm_model: str, vlm_model: str):
    """Evaluate a single question."""

    video_id = question_data['video_id']
    question_id = question_data['question_id']

    print(f"\n{'='*80}")
    print(f"Video: {video_id} | Question: {question_id}")
    print(f"Q: {question_data['question'][:100]}...")
    print(f"{'='*80}")

    # Step 1: OS Model
    print("\n[1/1] Running OS model...")
    os_pipeline = OSPipeline(
        llm_model_name=llm_model,
        vlm_model_name=vlm_model
    )

    # Format question properly
    formatted_question = {
        'question': question_data['question'],
        'options': question_data['options']
    }

    os_result = await os_query(
        model=os_pipeline,
        question=formatted_question,
        question_uid=question_id,
        vid_path=video_dir,
        answers_file=None,  # We'll handle saving ourselves
        max_iterations=15
    )

    if not os_result:
        print("  ✗ OS model failed")
        return None

    print(f"  ✓ OS Answer: {os_result.get('answer', 'N/A')}")

    # For now, just use OS model without critic
    final_result = os_result

    # Compile result
    result = {
        'video_id': video_id,
        'question_id': question_id,
        'question': question_data['question'],
        'options': question_data['options'],
        'ground_truth': question_data.get('answer'),
        'prediction': final_result.get('answer'),
        'reasoning': final_result.get('reasoning'),
        'frames': final_result.get('frames', []),
    }

    # Calculate correctness
    if result['ground_truth']:
        result['correct'] = (result['prediction'] == result['ground_truth'])

    return result


async def main():
    print("="*80)
    print("LongVideoBench Evaluation - Processed Videos Only")
    print("="*80)

    # Load dataset
    with open('/resource/longvideobench_200q.json', 'r') as f:
        data = json.load(f)

    questions = data['questions']

    # Find processed videos
    results_dir = "/resource/longvideobench_results"
    processed_videos = set()

    for video_dir in Path(results_dir).iterdir():
        if not video_dir.is_dir():
            continue

        embeddings_file = video_dir / "captions" / "frame_captions_enriched_embeddings.jsonl"
        if embeddings_file.exists():
            processed_videos.add(video_dir.name)

    print(f"\nFound {len(processed_videos)} processed videos")

    # Filter questions for processed videos
    eval_questions = [q for q in questions if q['video_id'] in processed_videos]
    print(f"Questions to evaluate: {len(eval_questions)}")

    if not eval_questions:
        print("No questions to evaluate!")
        return

    llm_model = "deepseek-ai/DeepSeek-V3.1"
    vlm_model = "meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8"

    results = []
    start_time = time.time()

    for i, q in enumerate(eval_questions, 1):
        print(f"\n{'#'*80}")
        print(f"Progress: {i}/{len(eval_questions)}")
        print(f"{'#'*80}")

        video_dir = os.path.join(results_dir, q['video_id'])

        try:
            result = await evaluate_question(q, video_dir, llm_model, vlm_model)
            if result:
                results.append(result)

                # Save intermediate results
                output_file = os.path.join(results_dir, "evaluation_results_partial.json")
                with open(output_file, 'w') as f:
                    json.dump({
                        'timestamp': datetime.now().isoformat(),
                        'progress': f"{len(results)}/{len(eval_questions)}",
                        'results': results
                    }, f, indent=2)

        except Exception as e:
            print(f"\n✗ Error evaluating {q['video_id']}/{q['question_id']}: {e}")
            import traceback
            traceback.print_exc()

    # Calculate metrics
    total_time = time.time() - start_time

    correct = sum(1 for r in results if r.get('correct'))
    total_with_gt = sum(1 for r in results if r.get('ground_truth'))

    metrics = {
        'total_questions': len(results),
        'total_with_ground_truth': total_with_gt,
        'correct': correct,
        'accuracy': (correct / total_with_gt * 100) if total_with_gt > 0 else 0,
        'total_time_seconds': total_time,
        'avg_time_per_question': total_time / len(results) if results else 0
    }

    # Save final results
    final_output = {
        'metadata': {
            'timestamp': datetime.now().isoformat(),
            'llm_model': llm_model,
            'vlm_model': vlm_model,
            'processed_videos': len(processed_videos),
            'evaluated_questions': len(results)
        },
        'metrics': metrics,
        'results': results
    }

    output_file = os.path.join(results_dir, "evaluation_results_final.json")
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
    print(f"Results saved to: {output_file}")
    print(f"{'='*80}")


if __name__ == "__main__":
    asyncio.run(main())
