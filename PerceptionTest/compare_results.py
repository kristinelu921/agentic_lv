#!/usr/bin/env python3
"""
Compare results between OpenAI and Open-Source models on Perception Test.

Usage:
    python compare_results.py
"""

import json
import os
from pathlib import Path

def load_results(results_dir):
    """Load summary results from a directory."""
    summary_file = Path(results_dir) / "perceptiontest_summary.json"

    if not summary_file.exists():
        return None

    with open(summary_file, 'r') as f:
        return json.load(f)

def compare_results():
    """Compare results between OpenAI and open-source versions."""

    openai_dir = "./perceptiontest_results_openai"
    opensource_dir = "./perceptiontest_results_50"

    print("="*80)
    print("PERCEPTION TEST RESULTS COMPARISON")
    print("="*80)
    print()

    # Load OpenAI results
    openai_results = load_results(openai_dir)
    if openai_results:
        print("✅ OpenAI Results (GPT-5.1 + GPT-4.1):")
        print(f"   Directory: {openai_dir}")
        print(f"   Total Questions: {openai_results['total_questions']}")
        print(f"   OS Model Accuracy: {openai_results['os_accuracy']:.2f}%")
        print(f"   Final Accuracy (with Critic): {openai_results['final_accuracy']:.2f}%")
        print(f"   LLM: {openai_results['llm_model']}")
        print(f"   VLM: {openai_results['vlm_model']}")
    else:
        print("❌ OpenAI Results: Not found")
        print(f"   Expected: {openai_dir}/perceptiontest_summary.json")

    print()

    # Load open-source results
    opensource_results = load_results(opensource_dir)
    if opensource_results:
        print("✅ Open-Source Results (DeepSeek + Llama):")
        print(f"   Directory: {opensource_dir}")
        print(f"   Total Questions: {opensource_results['total_questions']}")
        print(f"   OS Model Accuracy: {opensource_results['os_accuracy']:.2f}%")
        print(f"   Final Accuracy (with Critic): {opensource_results['final_accuracy']:.2f}%")
        print(f"   LLM: {opensource_results['llm_model']}")
        print(f"   VLM: {opensource_results['vlm_model']}")
    else:
        print("❌ Open-Source Results: Not found")
        print(f"   Expected: {opensource_dir}/perceptiontest_summary.json")

    print()
    print("="*80)

    # Calculate improvement if both exist
    if openai_results and opensource_results:
        print("COMPARISON:")
        print("="*80)

        os_improvement = openai_results['os_accuracy'] - opensource_results['os_accuracy']
        final_improvement = openai_results['final_accuracy'] - opensource_results['final_accuracy']

        print(f"OS Model Accuracy:")
        print(f"  Open-Source: {opensource_results['os_accuracy']:.2f}%")
        print(f"  OpenAI:      {openai_results['os_accuracy']:.2f}%")
        print(f"  Improvement: {os_improvement:+.2f}%")
        print()

        print(f"Final Accuracy (with Critic):")
        print(f"  Open-Source: {opensource_results['final_accuracy']:.2f}%")
        print(f"  OpenAI:      {openai_results['final_accuracy']:.2f}%")
        print(f"  Improvement: {final_improvement:+.2f}%")
        print()

        # Check if questions match
        if openai_results['total_questions'] != opensource_results['total_questions']:
            print(f"⚠️  WARNING: Different number of questions evaluated!")
            print(f"   OpenAI: {openai_results['total_questions']}")
            print(f"   Open-Source: {opensource_results['total_questions']}")

        print("="*80)
    elif not openai_results:
        print("Run OpenAI evaluation first:")
        print("  python3 run_perceptiontest_openai.py --max_videos 50")
    elif not opensource_results:
        print("Run open-source evaluation first:")
        print("  python3 run_perceptiontest.py --max_videos 50")

if __name__ == "__main__":
    compare_results()
