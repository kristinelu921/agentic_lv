#!/usr/bin/env python3
"""
Extract subtitles from CinePile HuggingFace dataset and save them to video directories.
"""

import json
import os
from pathlib import Path
from datasets import load_dataset
from collections import defaultdict

def extract_video_id_from_link(yt_link):
    """Extract video ID from YouTube link."""
    if not yt_link:
        return None
    if 'watch?v=' in yt_link:
        return yt_link.split('watch?v=')[1].split('&')[0]
    elif 'youtu.be/' in yt_link:
        return yt_link.split('youtu.be/')[1].split('?')[0]
    return None

def main():
    print("Loading CinePile dataset from HuggingFace...")
    dataset = load_dataset("tomg-group-umd/cinepile", "v2", split="test")
    print(f"Loaded {len(dataset)} test examples")

    # Group by video ID
    video_subtitles = defaultdict(list)
    video_metadata = {}

    for item in dataset:
        yt_link = item.get('yt_clip_link', '')
        video_id = extract_video_id_from_link(yt_link)

        if not video_id:
            continue

        # Store subtitles (all questions for same video should have same subtitles)
        if video_id not in video_metadata:
            video_metadata[video_id] = {
                'subtitles': item.get('subtitles', ''),
                'movie_name': item.get('movie_name', ''),
                'year': item.get('year', ''),
                'genre': item.get('genre', ''),
                'yt_clip_title': item.get('yt_clip_title', ''),
                'yt_clip_link': yt_link,
                'movie_scene': item.get('movie_scene', ''),
            }

    print(f"\nFound {len(video_metadata)} unique videos")

    # Save subtitles to video directories
    results_dir = Path('/resource/CinePile/CinePile/results')
    saved_count = 0
    missing_count = 0

    for video_id, metadata in video_metadata.items():
        video_dir = results_dir / video_id

        if not video_dir.exists():
            missing_count += 1
            continue

        subtitles = metadata['subtitles']

        if subtitles:
            # Save raw subtitles
            subtitle_file = video_dir / 'subtitles.txt'
            with open(subtitle_file, 'w', encoding='utf-8') as f:
                f.write(subtitles)

            # Save metadata
            metadata_file = video_dir / 'subtitle_metadata.json'
            with open(metadata_file, 'w', encoding='utf-8') as f:
                json.dump(metadata, f, indent=2)

            # Also create a clean version without tags
            clean_subs = subtitles.replace('<subtitle>', '').strip()
            clean_file = video_dir / 'subtitles_clean.txt'
            with open(clean_file, 'w', encoding='utf-8') as f:
                f.write(clean_subs)

            saved_count += 1
            print(f"✓ Saved subtitles for {video_id}")
        else:
            print(f"⚠ No subtitles for {video_id}")

    print(f"\n" + "="*60)
    print(f"Summary:")
    print(f"  Saved: {saved_count} videos")
    print(f"  Missing from results dir: {missing_count} videos")
    print(f"  Total in dataset: {len(video_metadata)} videos")
    print("="*60)

if __name__ == "__main__":
    main()
