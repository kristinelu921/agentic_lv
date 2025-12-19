#!/usr/bin/env python3
"""
Integrate subtitles into the frame caption structure so they can be searched.
Creates a subtitle_context.txt file in captions directory for easy reference by OS model.
"""

import json
import os
from pathlib import Path

def process_video_subtitles(video_dir):
    """Process subtitles for a single video."""
    video_dir = Path(video_dir)
    subtitle_file = video_dir / 'subtitles_clean.txt'
    captions_dir = video_dir / 'captions'

    if not subtitle_file.exists():
        return False, "No subtitles file"

    if not captions_dir.exists():
        return False, "No captions directory"

    # Read subtitles
    with open(subtitle_file, 'r', encoding='utf-8') as f:
        subtitle_text = f.read()

    # Clean up the subtitle text
    subtitle_lines = [line.strip() for line in subtitle_text.split('\n') if line.strip()]

    # Save subtitles in a format that's easy for the OS model to use
    # 1. Save as full dialogue transcript
    dialogue_file = captions_dir / 'dialogue_transcript.txt'
    with open(dialogue_file, 'w', encoding='utf-8') as f:
        f.write("DIALOGUE TRANSCRIPT:\n")
        f.write("==================\n\n")
        for line in subtitle_lines:
            f.write(f"{line}\n")

    # 2. Add dialogue to global summary for easy access
    global_summary_file = captions_dir / 'global_summary.txt'
    if global_summary_file.exists():
        with open(global_summary_file, 'r', encoding='utf-8') as f:
            existing_summary = f.read()

        # Append dialogue if not already there
        if "DIALOGUE TRANSCRIPT" not in existing_summary:
            with open(global_summary_file, 'a', encoding='utf-8') as f:
                f.write("\n\n" + "="*60 + "\n")
                f.write("DIALOGUE TRANSCRIPT\n")
                f.write("="*60 + "\n\n")
                for line in subtitle_lines:
                    f.write(f"{line}\n")

    # 3. Create searchable subtitle chunks (for semantic search later)
    # Group subtitles into ~30-second chunks (roughly 10-15 lines)
    subtitle_chunks_file = captions_dir / 'subtitle_chunks.json'
    chunk_size = 12  # lines per chunk
    chunks = []

    for i in range(0, len(subtitle_lines), chunk_size):
        chunk_lines = subtitle_lines[i:i+chunk_size]
        chunk_text = ' '.join(chunk_lines)
        chunks.append({
            'chunk_id': i // chunk_size,
            'start_line': i,
            'end_line': min(i + chunk_size, len(subtitle_lines)),
            'text': chunk_text
        })

    with open(subtitle_chunks_file, 'w', encoding='utf-8') as f:
        json.dump(chunks, f, indent=2)

    return True, f"Processed {len(subtitle_lines)} subtitle lines into {len(chunks)} chunks"

def main():
    results_dir = Path('/resource/CinePile/CinePile/results')

    success_count = 0
    fail_count = 0
    skip_count = 0

    for video_dir in sorted(results_dir.iterdir()):
        if not video_dir.is_dir():
            continue

        video_id = video_dir.name

        # Skip special directories
        if video_id in ['cinepile_results.json', 'cinepile_summary.json']:
            continue

        success, message = process_video_subtitles(video_dir)

        if success:
            print(f"✓ {video_id}: {message}")
            success_count += 1
        elif "No subtitles" in message:
            skip_count += 1
        else:
            print(f"✗ {video_id}: {message}")
            fail_count += 1

    print(f"\n" + "="*60)
    print(f"Summary:")
    print(f"  Success: {success_count}")
    print(f"  Failed: {fail_count}")
    print(f"  Skipped (no subtitles): {skip_count}")
    print("="*60)

if __name__ == "__main__":
    main()
