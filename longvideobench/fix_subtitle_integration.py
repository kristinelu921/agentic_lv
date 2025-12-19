#!/usr/bin/env python3
"""
Fix subtitle integration for LongVideoBench videos.

This script:
1. Converts string captions to proper dict format
2. Creates sorted captions
3. Downloads/integrates subtitles
4. Generates embeddings
"""

import asyncio
import json
import os
import re
import sys
from pathlib import Path
import subprocess

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from run_pipeline import (
    parse_srt_file,
    integrate_subtitles_with_captions,
    create_subtitle_summary
)


def convert_caption_format(video_dir: str) -> bool:
    """
    Convert string-based captions to dict format and create sorted version.

    Args:
        video_dir: Path to video directory

    Returns:
        True if successful
    """
    captions_file = os.path.join(video_dir, "captions/frame_captions.json")
    sorted_file = os.path.join(video_dir, "captions/frame_captions_sorted.json")

    if os.path.exists(sorted_file):
        print(f"  ✓ Sorted captions already exist")
        return True

    try:
        with open(captions_file, 'r') as f:
            captions = json.load(f)

        # Convert from string format to dict format
        # Format: "frames/frame_0005 seconds: A vehicle is parked..."
        dict_captions = []

        for caption_str in captions:
            # Parse the string format
            match = re.match(r'(frames/frame_\d{4})\s+seconds:\s*(.+)', caption_str)
            if match:
                frame_path = match.group(1) + ".jpg"
                caption_text = match.group(2)

                # Extract frame number for timestamp
                frame_match = re.search(r'frame_(\d{4})', frame_path)
                if frame_match:
                    timestamp = int(frame_match.group(1))

                    dict_captions.append({
                        'frame_path': frame_path,
                        'caption': caption_text,
                        'timestamp': timestamp
                    })

        # Sort by timestamp
        sorted_captions = sorted(dict_captions, key=lambda x: x['timestamp'])

        # Save sorted captions
        with open(sorted_file, 'w') as f:
            json.dump(sorted_captions, f, indent=2)

        print(f"  ✓ Converted {len(sorted_captions)} captions to dict format")
        return True

    except Exception as e:
        print(f"  ✗ Caption conversion failed: {e}")
        return False


def download_subtitles(video_id: str, youtube_url: str, video_dir: str) -> str:
    """
    Download subtitles from YouTube.

    Args:
        video_id: Video ID
        youtube_url: YouTube URL
        video_dir: Video directory path

    Returns:
        Path to subtitle file, or empty string if not available
    """
    subtitle_file = os.path.join(video_dir, f"{video_id}.en.srt")

    if os.path.exists(subtitle_file):
        print(f"  ✓ Subtitles already exist")
        return subtitle_file

    print(f"  Downloading subtitles from YouTube...")

    cmd = [
        "yt-dlp",
        "--write-auto-sub",
        "--sub-lang", "en",
        "--sub-format", "srt",
        "--skip-download",
        "-o", os.path.join(video_dir, video_id),
        "--quiet",
        "--no-warnings",
        youtube_url
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if os.path.exists(subtitle_file):
            print(f"  ✓ Downloaded subtitles")
            return subtitle_file
        else:
            print(f"  ⚠ No subtitles available")
            return ""
    except Exception as e:
        print(f"  ⚠ Subtitle download failed: {e}")
        return ""


def process_video(video_dir: str, video_id: str, youtube_url: str = None) -> bool:
    """
    Process a single video: convert captions, integrate subtitles, embed.

    Args:
        video_dir: Path to video directory
        video_id: Video ID
        youtube_url: YouTube URL (optional, for subtitle download)

    Returns:
        True if successful
    """
    print(f"\nProcessing {video_id}...")

    # Check if already done
    embeddings_file = os.path.join(video_dir, "captions/frame_captions_enriched_embeddings.jsonl")
    if os.path.exists(embeddings_file):
        print(f"  ✓ Already fully processed")
        return True

    # Step 1: Convert caption format
    if not convert_caption_format(video_dir):
        return False

    # Step 2: Download subtitles (if YouTube URL provided)
    subtitle_file = ""
    if youtube_url:
        subtitle_file = download_subtitles(video_id, youtube_url, video_dir)
    else:
        # Check if subtitle file already exists
        potential_srt = os.path.join(video_dir, f"{video_id}.en.srt")
        if os.path.exists(potential_srt):
            subtitle_file = potential_srt
            print(f"  ✓ Using existing subtitle file")

    # Step 3: Integrate subtitles with captions
    enriched_file = os.path.join(video_dir, "captions/frame_captions_enriched.json")
    if not os.path.exists(enriched_file):
        print(f"  Integrating subtitles...")
        captions_sorted = os.path.join(video_dir, "captions/frame_captions_sorted.json")

        if subtitle_file:
            integrate_subtitles_with_captions(captions_sorted, subtitle_file, enriched_file)

            # Also create subtitle summary
            subtitle_summary = os.path.join(video_dir, "captions/subtitle_summary.txt")
            create_subtitle_summary(subtitle_file, subtitle_summary)
        else:
            # No subtitles, just copy sorted captions
            with open(captions_sorted, 'r') as f:
                captions = json.load(f)
            with open(enriched_file, 'w') as f:
                json.dump(captions, f, indent=2)
            print(f"  ✓ Created enriched captions (no subtitles)")
    else:
        print(f"  ✓ Enriched captions already exist")

    # Step 4: Embed captions
    if not os.path.exists(embeddings_file):
        print(f"  Embedding captions...")
        try:
            from embed_frame_captions import embed_one

            # embed_one is async, so we need to run it properly
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            loop.run_until_complete(embed_one(enriched_file, embeddings_file))
            loop.close()

            print(f"  ✓ Embedded captions")
        except Exception as e:
            print(f"  ✗ Embedding failed: {e}")
            import traceback
            traceback.print_exc()
            return False
    else:
        print(f"  ✓ Embeddings already exist")

    print(f"✓ Video {video_id} fully processed!")
    return True


def main():
    """Process all videos in longvideobench_results directory."""

    results_dir = "/resource/longvideobench_results"

    # Get all video directories
    video_dirs = [d for d in Path(results_dir).iterdir() if d.is_dir() and not d.name.startswith('.')]

    print(f"Found {len(video_dirs)} video directories")
    print(f"{'='*80}\n")

    # Load video metadata if available
    metadata_file = "/resource/longvideobench_200q.json"
    video_metadata = {}

    if os.path.exists(metadata_file):
        with open(metadata_file, 'r') as f:
            data = json.load(f)
            video_metadata = data.get('videos', {})

    successful = 0
    failed = 0

    for i, video_dir in enumerate(sorted(video_dirs), 1):
        video_id = video_dir.name
        youtube_url = None

        # Get YouTube URL from metadata if available
        if video_id in video_metadata:
            youtube_url = video_metadata[video_id].get('youtube_url')

        print(f"[{i}/{len(video_dirs)}] {video_id}")

        if process_video(str(video_dir), video_id, youtube_url):
            successful += 1
        else:
            failed += 1

    print(f"\n{'='*80}")
    print(f"Processing complete!")
    print(f"  Successful: {successful}")
    print(f"  Failed: {failed}")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
