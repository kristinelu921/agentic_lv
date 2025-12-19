#!/usr/bin/env python3
"""
Create results file using only OS Model answers (no critic pass).
"""

import json
import re
import glob
from pathlib import Path
from load_dataset import load_hourvideo

def extract_answer_from_os_model(os_model_file):
    """Extract answer from OS model JSON file."""
    try:
        with open(os_model_file, 'r') as f:
            messages = json.load(f)

        # Find the last assistant message
        for msg in reversed(messages):
            if msg.get('role') == 'assistant':
                content = msg.get('content', '')

                # Try to parse as JSON
                try:
                    # Look for JSON in the content
                    json_match = re.search(r'\{[^}]*"answer"\s*:\s*"([A-E])"[^}]*\}', content, re.DOTALL)
                    if json_match:
                        return json_match.group(1)

                    # Try direct JSON parse
                    data = json.loads(content)
                    if 'answer' in data:
                        answer = data['answer']
                        if answer in ['A', 'B', 'C', 'D', 'E']:
                            return answer
                except:
                    pass

                # Fallback: look for single letter
                if content.strip() in ['A', 'B', 'C', 'D', 'E']:
                    return content.strip()

        return None
    except Exception as e:
        print(f"Error reading {os_model_file}: {e}")
        return None


def main():
    # Load complete results as a template
    with open('results_dev/dev_results_final_COMPLETE.json', 'r') as f:
        results = json.load(f)

    print("Extracting OS Model answers (before critic)...")

    changes = 0
    missing = 0

    for video_uid, video_data in results.items():
        video_dir = Path(f"data/video_dirs/{video_uid}")

        for q in video_data['benchmark_dataset']:
            qid = q['qid']

            # Skip image questions (no OS model files for them)
            if '.png' in q.get('answer_1', ''):
                continue

            # Find the OS model file
            os_model_file = video_dir / f"{qid}_os_model.json"

            if os_model_file.exists():
                os_answer = extract_answer_from_os_model(os_model_file)

                if os_answer:
                    old_answer = q['predicted_answer_label']
                    q['predicted_answer_label'] = os_answer

                    if old_answer != os_answer:
                        changes += 1
                        # print(f"{qid}: {old_answer} → {os_answer}")
                else:
                    missing += 1
                    print(f"⚠️  Could not extract answer from {qid}")
            else:
                missing += 1
                print(f"⚠️  Missing OS model file: {os_model_file}")

    print(f"\n✓ Extracted OS Model answers")
    print(f"  Changes from critic version: {changes}")
    print(f"  Missing/failed: {missing}")

    # Save
    output_file = Path("results_dev/dev_results_OS_MODEL_ONLY.json")
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n✓ Saved to: {output_file}")

if __name__ == "__main__":
    main()
