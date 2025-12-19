#!/usr/bin/env python3
"""
Quick test script for Perception Test pipeline.
Tests on 1-2 videos with limited questions to verify setup.

Usage:
    python test_perceptiontest_quick.py
"""

import asyncio
import sys
import os

from run_perceptiontest import run_perceptiontest_evaluation


async def main():
    print("="*80)
    print("Quick Test: Perception Test Pipeline")
    print("="*80)
    print("\nThis will test the pipeline on 2 videos with 2 questions each")
    print("to verify your setup is working correctly.\n")

    await run_perceptiontest_evaluation(
        dataset_config="mc_question_val",  # Validation split has ground truth
        output_dir="./test_output",
        videos_dir="./perceptiontest_videos",
        llm_model="deepseek-ai/DeepSeek-V3.1",
        vlm_model="meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8",
        max_videos=2,
        max_questions_per_video=2,
        use_critic=False,  # Disable critic for quick test
        skip_existing=True
    )

    print("\n" + "="*80)
    print("Quick test complete!")
    print("="*80)
    print("\nIf this completed successfully, you can run the full evaluation with:")
    print("  python run_perceptiontest.py --config mc_question_val --max_videos 10")


if __name__ == "__main__":
    asyncio.run(main())
