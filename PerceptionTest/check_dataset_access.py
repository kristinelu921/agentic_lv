#!/usr/bin/env python3
"""
Check access to Perception Test dataset and attempt to find video sources.
"""
import sys
from datasets import load_dataset

print("Checking Perception Test dataset access...\n")

try:
    # Load validation split
    print("Loading mc_question_val configuration...")
    ds = load_dataset("lmms-lab/PerceptionTest", "mc_question_val", split="validation")
    print(f"✓ Successfully loaded dataset: {len(ds)} examples\n")

    # Show first example
    print("First example structure:")
    first = ds[0]
    for key, value in first.items():
        if isinstance(value, str) and len(value) > 100:
            print(f"  {key}: {value[:100]}...")
        else:
            print(f"  {key}: {value}")

    # Check unique videos
    video_names = set(ex['video_name'] for ex in ds)
    print(f"\n✓ Found {len(video_names)} unique videos")
    print(f"  Example video names: {list(video_names)[:5]}")

    # Check if dataset contains video data or just metadata
    print("\n" + "="*80)
    print("VIDEO ACCESS CHECK")
    print("="*80)

    if 'video' in first or 'video_path' in first or 'video_url' in first:
        print("✓ Dataset may contain video data or paths!")
        for key in first.keys():
            if 'video' in key.lower():
                print(f"  Found field: {key} = {first[key]}")
    else:
        print("⚠ Dataset contains only metadata (questions/answers)")
        print("  Videos must be downloaded separately from:")
        print("  https://github.com/deepmind/perception_test")

    print("\n" + "="*80)
    print("NEXT STEPS")
    print("="*80)
    print("\n1. Download videos from official source:")
    print("   https://github.com/deepmind/perception_test")
    print("\n2. Place videos in: ./perceptiontest_videos/")
    print("   Format: video_XXXX.mp4 or video_XXXX.avi")
    print("\n3. Run test: python test_perceptiontest_quick.py")

except Exception as e:
    print(f"✗ Error loading dataset: {e}")
    print("\nTroubleshooting:")
    print("1. Check internet connection")
    print("2. Login to HuggingFace: huggingface-cli login")
    print("3. Check dataset access: https://huggingface.co/datasets/lmms-lab/PerceptionTest")
    sys.exit(1)
