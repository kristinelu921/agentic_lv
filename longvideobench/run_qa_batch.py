#!/usr/bin/env python3
"""
Run Q&A evaluation on all processed videos using one_question.py
"""

import json
import subprocess
import sys
import time
from pathlib import Path
from datetime import datetime

def main():
    print("="*80)
    print("LongVideoBench Q&A Evaluation")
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

    results = []
    start_time = time.time()

    for i, q in enumerate(eval_questions, 1):
        video_id = q['video_id']
        question_id = q['question_id']
        question_text = q['question']

        print(f"\n[{i}/{len(eval_questions)}] {video_id}/{question_id}")
        print(f"Q: {question_text[:80]}...")

        # Run one_question_fixed.py
        cmd = [
            'python3',
            '/resource/longvideobench/one_question_fixed.py',
            results_dir,
            video_id,
            question_id,
            question_text
        ]

        try:
            # Run from scripts directory so imports work
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=600,
                cwd='/resource/longvideobench'
            )

            # Parse answer from output
            answer_file = Path(results_dir) / video_id / f"{video_id}_answers.json"

            if answer_file.exists():
                with open(answer_file) as f:
                    answers_data = json.load(f)

                # Find this question's answer
                answer_entry = next((a for a in answers_data if a['uid'] == question_id), None)

                if answer_entry:
                    result_entry = {
                        'video_id': video_id,
                        'question_id': question_id,
                        'question': question_text,
                        'options': q['options'],
                        'ground_truth': q.get('answer'),
                        'prediction': answer_entry.get('answer'),
                        'reasoning': answer_entry.get('reasoning'),
                        'frames': answer_entry.get('frames', [])
                    }

                    if result_entry['ground_truth']:
                        result_entry['correct'] = (result_entry['prediction'] == result_entry['ground_truth'])

                    results.append(result_entry)
                    print(f"  ✓ Answer: {result_entry['prediction']}")
                else:
                    print(f"  ✗ No answer found in file")
            else:
                print(f"  ✗ Answer file not created")

        except subprocess.TimeoutExpired:
            print(f"  ✗ Timeout")
        except Exception as e:
            print(f"  ✗ Error: {e}")

        # Save intermediate results every 10 questions
        if i % 10 == 0:
            with open(f'{results_dir}/eval_progress.json', 'w') as f:
                json.dump({'completed': i, 'total': len(eval_questions), 'results': results}, f, indent=2)

    # Calculate final metrics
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
            'evaluated_questions': len(results),
            'processed_videos': len(processed)
        },
        'metrics': metrics,
        'results': results
    }

    output_file = f'{results_dir}/qa_evaluation_results.json'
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
    main()
