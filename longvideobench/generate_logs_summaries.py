#!/usr/bin/env python3
"""
Generate CES logs and global summaries for processed videos.
"""

import asyncio
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from caption_frames_os import create_logs, CES_log_prompt, global_summary_prompt


async def process_video(video_dir: str, video_id: str) -> bool:
    """Generate CES logs and global summary for a video."""

    print(f"\nProcessing {video_id}...")

    captions_file = os.path.join(video_dir, "captions/frame_captions_sorted.json")
    ces_logs_file = os.path.join(video_dir, "captions/CES_logs.txt")
    summary_file = os.path.join(video_dir, "captions/global_summary.txt")
    frames_dir = os.path.join(video_dir, "frames")

    # Check if already done
    if os.path.exists(ces_logs_file) and os.path.exists(summary_file):
        print(f"  ✓ Already has logs and summary")
        return True

    # Generate CES logs
    if not os.path.exists(ces_logs_file):
        print(f"  Generating CES logs...")
        try:
            await create_logs(
                captions_dir=captions_file,
                output_file=ces_logs_file,
                prompt_fct=CES_log_prompt,
                frames_dir=frames_dir
            )
            print(f"  ✓ CES logs generated")
        except Exception as e:
            print(f"  ✗ CES logs failed: {e}")
            return False
    else:
        print(f"  ✓ CES logs already exist")

    # Generate global summary
    if not os.path.exists(summary_file):
        print(f"  Generating global summary...")
        try:
            await create_logs(
                captions_dir=captions_file,
                output_file=summary_file,
                prompt_fct=global_summary_prompt,
                frames_dir=frames_dir
            )
            print(f"  ✓ Global summary generated")
        except Exception as e:
            print(f"  ✗ Global summary failed: {e}")
            return False
    else:
        print(f"  ✓ Global summary already exists")

    print(f"✓ Video {video_id} complete!")
    return True


async def main():
    print("="*80)
    print("Generating CES Logs and Global Summaries")
    print("="*80)

    results_dir = "/resource/longvideobench_results"

    # Find processed videos (those with enriched embeddings)
    processed_videos = []
    for video_dir in Path(results_dir).iterdir():
        if not video_dir.is_dir():
            continue

        embeddings_file = video_dir / "captions" / "frame_captions_enriched_embeddings.jsonl"
        if embeddings_file.exists():
            processed_videos.append((str(video_dir), video_dir.name))

    print(f"\nFound {len(processed_videos)} processed videos\n")

    successful = 0
    failed = 0

    for i, (video_dir, video_id) in enumerate(processed_videos, 1):
        print(f"[{i}/{len(processed_videos)}] {video_id}")

        if await process_video(video_dir, video_id):
            successful += 1
        else:
            failed += 1

    print(f"\n{'='*80}")
    print(f"Processing complete!")
    print(f"  Successful: {successful}")
    print(f"  Failed: {failed}")
    print(f"{'='*80}")


if __name__ == "__main__":
    asyncio.run(main())
