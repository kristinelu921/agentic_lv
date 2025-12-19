#!/usr/bin/env python3
"""
LongVideoBench 200 Question Evaluation Pipeline

Complete end-to-end pipeline:
1. Download videos from YouTube
2. Extract frames at 1 FPS
3. Generate frame captions with VLM
4. Download/parse subtitles
5. Integrate subtitles with captions
6. Embed enriched captions
7. Run evaluation with tracing
"""

import asyncio
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

# Add parent scripts directory
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from run_pipeline import (
    extract_frames_ffmpeg,
    integrate_subtitles_with_captions,
    create_subtitle_summary,
    setup_video_directory,
    process_longvideobench_question
)
from caption_frames_os import caption_frame_with_os, sort_captions


async def download_and_process_video(
    video_info: dict,
    output_dir: str,
    vlm_model: str
) -> str:
    """
    Download and fully process a single video.
    Returns path to processed video directory.
    """
    video_id = video_info['video_id']
    youtube_url = video_info['youtube_url']

    print(f"\n{'='*80}")
    print(f"Processing video: {video_id}")
    print(f"Questions: {video_info['question_count']}")
    print(f"{'='*80}")

    vid_path = os.path.join(output_dir, video_id)
    os.makedirs(vid_path, exist_ok=True)

    # Check if already processed
    embeddings_file = os.path.join(vid_path, "captions/frame_captions_enriched_embeddings.jsonl")
    if os.path.exists(embeddings_file):
        print(f"✓ Video {video_id} already processed")
        return vid_path

    video_file = os.path.join(vid_path, f"{video_id}.mp4")
    frames_dir = os.path.join(vid_path, "frames")
    captions_dir = os.path.join(vid_path, "captions")

    os.makedirs(frames_dir, exist_ok=True)
    os.makedirs(captions_dir, exist_ok=True)

    # Step 1: Download video
    if not os.path.exists(video_file):
        print(f"  [1/6] Downloading from YouTube...")
        import subprocess
        cmd = [
            "yt-dlp",
            "-f", "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
            "-o", video_file,
            "--no-playlist",
            "--quiet",
            "--no-warnings",
            youtube_url
        ]

        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            if result.returncode != 0 or not os.path.exists(video_file):
                print(f"  ✗ Failed to download: {result.stderr}")
                return None
            print(f"  ✓ Downloaded ({os.path.getsize(video_file) / 1024 / 1024:.1f} MB)")
        except Exception as e:
            print(f"  ✗ Download error: {e}")
            return None
    else:
        print(f"  [1/6] Video already downloaded")

    # Step 2: Extract frames
    if not os.path.exists(frames_dir) or len(list(Path(frames_dir).glob("*.jpg"))) == 0:
        print(f"  [2/6] Extracting frames at 1 FPS...")
        if not extract_frames_ffmpeg(video_file, frames_dir, fps=1):
            print(f"  ✗ Frame extraction failed")
            return None
        frame_count = len(list(Path(frames_dir).glob("*.jpg")))
        print(f"  ✓ Extracted {frame_count} frames")
    else:
        print(f"  [2/6] Frames already extracted")

    # Step 3: Caption frames
    captions_file = os.path.join(captions_dir, "frame_captions.json")
    if not os.path.exists(captions_file):
        print(f"  [3/6] Captioning frames with VLM...")
        try:
            original_dir = os.getcwd()
            os.chdir(vid_path)
            await caption_frame_with_os(
                frames_dir="frames",
                output_file="captions/frame_captions.json",
                max_concurrent=10
            )
            sort_captions(vid_path)
            os.chdir(original_dir)
            print(f"  ✓ Captioned frames")
        except Exception as e:
            print(f"  ✗ Captioning failed: {e}")
            os.chdir(original_dir)
            return None
    else:
        print(f"  [3/6] Captions already exist")

    # Step 4: Download and process subtitles
    subtitle_file = os.path.join(vid_path, f"{video_id}.en.srt")
    if not os.path.exists(subtitle_file):
        print(f"  [4/6] Downloading subtitles...")
        import subprocess
        cmd = [
            "yt-dlp",
            "--write-auto-sub",
            "--sub-lang", "en",
            "--sub-format", "srt",
            "--skip-download",
            "-o", os.path.join(vid_path, video_id),
            "--quiet",
            youtube_url
        ]

        try:
            subprocess.run(cmd, capture_output=True, timeout=120)
            if os.path.exists(subtitle_file):
                print(f"  ✓ Downloaded subtitles")
            else:
                print(f"  ⚠ No subtitles available, continuing without")
                subtitle_file = ""
        except Exception as e:
            print(f"  ⚠ Subtitle download failed: {e}, continuing without")
            subtitle_file = ""
    else:
        print(f"  [4/6] Subtitles already downloaded")

    # Step 5: Integrate subtitles with captions
    enriched_file = os.path.join(captions_dir, "frame_captions_enriched.json")
    if not os.path.exists(enriched_file):
        print(f"  [5/6] Integrating subtitles...")
        captions_sorted = os.path.join(captions_dir, "frame_captions_sorted.json")
        integrate_subtitles_with_captions(captions_sorted, subtitle_file, enriched_file)
        print(f"  ✓ Created enriched captions")
    else:
        print(f"  [5/6] Enriched captions already exist")

    # Step 6: Embed captions
    if not os.path.exists(embeddings_file):
        print(f"  [6/6] Embedding captions...")
        try:
            from embed_frame_captions import main as embed_main
            old_argv = sys.argv
            sys.argv = ['embed_frame_captions.py', enriched_file, embeddings_file]
            embed_main()
            sys.argv = old_argv
            print(f"  ✓ Embedded captions")
        except Exception as e:
            print(f"  ✗ Embedding failed: {e}")
            return None
    else:
        print(f"  [6/6] Embeddings already exist")

    print(f"✓ Video {video_id} fully processed!")
    return vid_path


async def main():
    print("="*80)
    print("LongVideoBench 200 Question Evaluation")
    print("="*80)

    # Load questions
    with open('/resource/longvideobench_200q.json', 'r') as f:
        data = json.load(f)

    questions = data['questions']
    videos = data['videos']

    print(f"\nDataset:")
    print(f"  Questions: {len(questions)}")
    print(f"  Videos: {len(videos)}")

    output_dir = "/resource/longvideobench_results"
    os.makedirs(output_dir, exist_ok=True)

    llm_model = "deepseek-ai/DeepSeek-V3.1"
    vlm_model = "meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8"

    start_time = time.time()

    # Phase 1: Download and process all videos
    print(f"\n{'='*80}")
    print("PHASE 1: Processing Videos")
    print(f"{'='*80}\n")

    processed_videos = {}
    for i, (vid_id, vid_info) in enumerate(videos.items(), 1):
        print(f"\n[Video {i}/{len(videos)}] {vid_id}")
        vid_path = await download_and_process_video(vid_info, output_dir, vlm_model)
        if vid_path:
            processed_videos[vid_id] = vid_path
        else:
            print(f"⚠ Skipping video {vid_id} due to processing errors")

    print(f"\n✓ Processed {len(processed_videos)}/{len(videos)} videos")

    # Phase 2: Run evaluation on all questions
    print(f"\n{'='*80}")
    print("PHASE 2: Evaluating Questions")
    print(f"{'='*80}\n")

    results = []
    traces_dir = os.path.join(output_dir, "traces")
    os.makedirs(traces_dir, exist_ok=True)

    for i, q in enumerate(questions, 1):
        video_id = q['video_id']

        if video_id not in processed_videos:
            print(f"\n[{i}/{len(questions)}] Skipping {q['question_id']} - video not processed")
            continue

        print(f"\n[{i}/{len(questions)}] {video_id}/{q['question_id']}")
        print(f"Question: {q['question'][:80]}...")

        # Format for pipeline
        example = {
            'video_id': video_id,
            'question_id': q['question_id'],
            'question': q['question'],
            'options': q['options'],
            'answer': q['answer'],
            'category': q['category']
        }

        try:
            result = await process_longvideobench_question(
                example=example,
                output_dir=output_dir,
                llm_model=llm_model,
                vlm_model=vlm_model,
                use_critic=False
            )

            if result:
                results.append(result)
                print(f"  Answer: {result.get('final_prediction')} (GT: {q['answer']})")
                print(f"  Correct: {result.get('final_correct')}")

            # Save checkpoint every 10 questions
            if i % 10 == 0:
                checkpoint_file = os.path.join(output_dir, f"checkpoint_{i}.json")
                with open(checkpoint_file, 'w') as f:
                    json.dump(results, f, indent=2)
                print(f"\n✓ Checkpoint saved: {i} questions")

        except Exception as e:
            print(f"  ✗ Error: {e}")
            continue

    # Calculate final metrics
    total_time = time.time() - start_time

    correct = sum(1 for r in results if r.get('final_correct'))
    total = len(results)

    metrics = {
        'summary': {
            'total_questions': total,
            'videos_processed': len(processed_videos),
            'videos_total': len(videos),
            'correct': correct,
            'accuracy': correct / total * 100 if total > 0 else 0,
            'total_time_seconds': total_time,
            'total_time_hours': total_time / 3600
        },
        'per_category': {}
    }

    # Per-category breakdown
    categories = set(r.get('category') for r in results if r.get('category'))
    for cat in categories:
        cat_results = [r for r in results if r.get('category') == cat]
        cat_correct = sum(1 for r in cat_results if r.get('final_correct'))
        metrics['per_category'][cat] = {
            'total': len(cat_results),
            'correct': cat_correct,
            'accuracy': cat_correct / len(cat_results) * 100
        }

    # Save final results
    final_output = {
        'metadata': {
            'timestamp': datetime.now().isoformat(),
            'dataset': 'LongVideoBench',
            'subset': 'validation',
            'llm_model': llm_model,
            'vlm_model': vlm_model
        },
        'metrics': metrics,
        'results': results
    }

    results_file = os.path.join(output_dir, 'longvideobench_200q_results.json')
    with open(results_file, 'w') as f:
        json.dump(final_output, f, indent=2)

    # Print summary
    print(f"\n{'='*80}")
    print("EVALUATION COMPLETE")
    print(f"{'='*80}")
    print(f"Total questions: {total}")
    print(f"Correct: {correct}")
    print(f"Accuracy: {metrics['summary']['accuracy']:.2f}%")
    print(f"Total time: {total_time/3600:.1f} hours")
    print(f"\nResults: {results_file}")
    print(f"Traces: {traces_dir}")
    print(f"{'='*80}")


if __name__ == "__main__":
    asyncio.run(main())
