#!/usr/bin/env python3
"""
VideoMME Dataset Adapter for Long-Context Video Understanding Pipeline

This script adapts the existing pipeline to work with the VideoMME dataset from HuggingFace.

Usage:
    python run_videomme.py --output_dir ./videomme_results --subset validation --max_videos 10

Dataset structure:
    - video_id: Video identifier
    - videoID: YouTube video ID
    - question: Question text
    - options: List of 4 options [A, B, C, D]
    - answer: Correct answer letter
    - duration: Video duration category
    - domain: Content domain
    - sub_category: Content subcategory
"""

import argparse
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Any, Optional

# Import existing pipeline components
from caption_frames_os import (
    caption_frame_with_os,
    create_logs,
    CES_log_prompt,
    global_summary_prompt,
    sort_captions
)
from os_model import Pipeline as OSPipeline, query_model_iterative_with_retry as os_query
from critic_model_os import CriticPipeline, critic_assess
from critic_response import (
    Pipeline as CriticRespPipeline,
    query_model_iterative_with_retry as critic_resp_query,
    create_enhanced_prompt,
)


def download_youtube_video(video_id: str, output_path: str) -> bool:
    """
    Download YouTube video using yt-dlp.

    Args:
        video_id: YouTube video ID
        output_path: Path to save the video file

    Returns:
        True if successful, False otherwise
    """
    try:
        # Check if yt-dlp is installed
        subprocess.run(["yt-dlp", "--version"], capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("ERROR: yt-dlp not found. Install with: pip install yt-dlp")
        return False

    try:
        url = f"https://www.youtube.com/watch?v={video_id}"
        cmd = [
            "yt-dlp",
            "-f", "best[ext=mp4]/best",  # Prefer mp4 format
            "-o", output_path,
            url
        ]

        print(f"Downloading video {video_id}...")
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)

        if result.returncode != 0:
            print(f"Download failed: {result.stderr}")
            return False

        return os.path.exists(output_path)

    except subprocess.TimeoutExpired:
        print(f"Download timed out for video {video_id}")
        return False
    except Exception as e:
        print(f"Error downloading video {video_id}: {e}")
        return False


def extract_frames_at_fps(video_path: str, frames_dir: str, fps: int = 1) -> bool:
    """
    Extract frames from video at specified FPS using ffmpeg.

    Args:
        video_path: Path to video file
        frames_dir: Directory to save extracted frames
        fps: Frames per second to extract (default: 1)

    Returns:
        True if successful, False otherwise
    """
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("ERROR: ffmpeg not found. Install with: sudo apt-get install ffmpeg")
        return False

    os.makedirs(frames_dir, exist_ok=True)

    try:
        # Extract frames at specified FPS
        output_pattern = os.path.join(frames_dir, "frame_%04d.jpg")

        cmd = [
            "ffmpeg",
            "-i", video_path,
            "-vf", f"fps={fps}",
            "-q:v", "2",  # High quality
            output_pattern,
            "-y"
        ]

        print(f"Extracting frames from {video_path} at {fps} FPS...")
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)

        if result.returncode != 0:
            print(f"Frame extraction failed: {result.stderr}")
            return False

        frame_count = len(list(Path(frames_dir).glob("frame_*.jpg")))
        print(f"Extracted {frame_count} frames")
        return frame_count > 0

    except subprocess.TimeoutExpired:
        print("Frame extraction timed out")
        return False
    except Exception as e:
        print(f"Error extracting frames: {e}")
        return False


def detect_scene_changes(video_path: str, output_dir: str, scene_threshold: float = 0.4) -> Optional[str]:
    """
    Detect scene changes in video and store frame numbers where changes occur.
    Does NOT extract frames - use extract_frames_at_fps() first.

    Args:
        video_path: Path to video file
        output_dir: Directory to save scene_changes.json
        scene_threshold: Scene change detection threshold (0.0-1.0, default 0.4)
                        Lower = more sensitive, higher = less sensitive

    Returns:
        Path to scene_changes.json if successful, None otherwise
    """
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
        subprocess.run(["ffprobe", "-version"], capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("ERROR: ffmpeg/ffprobe not found. Install with: sudo apt-get install ffmpeg")
        return None

    try:
        #Step 1: Get video FPS and duration
        probe_cmd = [
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=r_frame_rate,duration",
            "-of", "json",
            video_path
        ]

        probe_result = subprocess.run(probe_cmd, capture_output=True, text=True, timeout=60)
        if probe_result.returncode != 0:
            print(f"Failed to probe video: {probe_result.stderr}")
            return None

        probe_data = json.loads(probe_result.stdout)
        stream = probe_data['streams'][0]

        # Parse frame rate
        fps_str = stream['r_frame_rate']
        fps_num, fps_den = map(int, fps_str.split('/'))
        video_fps = fps_num / fps_den

        duration = float(stream.get('duration', 0))
        print(f"Video info: {video_fps:.2f} FPS, {duration:.2f}s duration")

        # Step 2: Detect scene changes
        print(f"Detecting scene changes (threshold={scene_threshold})...")

        scene_cmd = [
            "ffmpeg",
            "-i", video_path,
            "-vf", f"select='gt(scene,{scene_threshold})',showinfo",
            "-vsync", "vfr",
            "-f", "null",
            "-"
        ]

        result = subprocess.run(scene_cmd, capture_output=True, text=True, timeout=600)

        # Parse showinfo output to extract timestamps
        scene_change_times = []
        for line in result.stderr.split('\n'):
            if 'Parsed_showinfo' in line and 'pts_time:' in line:
                try:
                    pts_time_idx = line.index('pts_time:')
                    pts_time_str = line[pts_time_idx:].split()[0].split(':')[1]
                    timestamp = float(pts_time_str)
                    scene_change_times.append(timestamp)
                except (ValueError, IndexError):
                    continue

        # Convert timestamps to frame numbers (assuming 1 FPS extraction)
        # Frame 1 = 0s, Frame 2 = 1s, etc.
        scene_change_frames = [int(round(t)) + 1 for t in scene_change_times]  # +1 because frames start at 1

        print(f"Detected {len(scene_change_frames)} scene changes at frames: {scene_change_frames[:10]}{'...' if len(scene_change_frames) > 10 else ''}")

        # Step 3: Save scene changes to JSON
        scene_changes_file = os.path.join(output_dir, "scene_changes.json")
        scene_data = {
            "video_fps": video_fps,
            "duration": duration,
            "extraction_fps": 1,  # We extract at 1 FPS
            "scene_threshold": scene_threshold,
            "scene_change_count": len(scene_change_frames),
            "scene_change_frames": scene_change_frames,  # List of frame numbers where scene changes occur
            "scene_change_times": [round(t, 2) for t in scene_change_times]  # List of timestamps
        }

        with open(scene_changes_file, 'w') as f:
            json.dump(scene_data, f, indent=2)

        print(f"Scene changes saved to {scene_changes_file}")
        return scene_changes_file

    except subprocess.TimeoutExpired:
        print("Scene detection timed out")
        return None
    except Exception as e:
        print(f"Error detecting scene changes: {e}")
        import traceback
        traceback.print_exc()
        return None


def get_frames_to_caption(scene_changes_file: str, window_size: int = 3) -> List[int]:
    """
    Get list of frame numbers to caption based on scene changes.
    Captions frames in a window around each scene change.

    Args:
        scene_changes_file: Path to scene_changes.json
        window_size: Number of frames before and after each scene change (default: 3)

    Returns:
        Sorted list of unique frame numbers to caption
    """
    with open(scene_changes_file, 'r') as f:
        scene_data = json.load(f)

    scene_change_frames = scene_data.get('scene_change_frames', [])

    frames_to_caption = set()
    for frame_num in scene_change_frames:
        # Add frames in window: [frame_num - window_size, frame_num + window_size]
        for offset in range(-window_size, window_size + 1):
            f = frame_num + offset
            if f > 0:  # Frame numbers start at 1
                frames_to_caption.add(f)

    return sorted(list(frames_to_caption))


async def setup_video_directory(
    video_id: str,
    youtube_id: str,
    output_dir: str,
    vlm_model: str,
    skip_existing: bool = True
) -> Optional[str]:
    """
    Setup video directory with all necessary preprocessing:
    1. Download video from YouTube
    2. Extract frames at 1 FPS
    3. Generate frame captions
    4. Generate CES logs and global summary
    5. Embed captions for semantic search

    Args:
        video_id: VideoMME video identifier
        youtube_id: YouTube video ID
        output_dir: Base output directory
        vlm_model: VLM model name for captioning
        skip_existing: Skip if video already processed

    Returns:
        Path to video directory if successful, None otherwise
    """
    vid_path = os.path.join(output_dir, video_id)
    frames_dir = os.path.join(vid_path, "frames")
    captions_dir = os.path.join(vid_path, "captions")

    # Check if already processed
    if skip_existing:
        embeddings_file = os.path.join(captions_dir, "frame_captions_sorted_embeddings.jsonl")
        if os.path.exists(embeddings_file):
            print(f"Video {video_id} already processed, skipping...")
            return vid_path

    os.makedirs(vid_path, exist_ok=True)
    os.makedirs(captions_dir, exist_ok=True)

    # Save video metadata
    metadata = {
        "video_id": video_id,
        "youtube_id": youtube_id,
        "youtube_url": f"https://www.youtube.com/watch?v={youtube_id}",
        "status": "processing"
    }
    with open(os.path.join(vid_path, f"{video_id}.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    # Step 1: Download video
    video_path = os.path.join(vid_path, f"{video_id}.mp4")
    if not os.path.exists(video_path):
        if not download_youtube_video(youtube_id, video_path):
            print(f"Failed to download video {video_id}")
            return None
    else:
        print(f"Video already downloaded: {video_path}")

    # Step 2: Extract ALL frames at 1 FPS
    if not os.path.exists(frames_dir) or len(list(Path(frames_dir).glob("frame_*.jpg"))) == 0:
        if not extract_frames_at_fps(video_path, frames_dir, fps=1):
            print(f"Failed to extract frames for video {video_id}")
            return None
    else:
        print(f"Frames already extracted: {frames_dir}")

    # Step 3: Detect scene changes
    scene_changes_file = os.path.join(vid_path, "scene_changes.json")
    if not os.path.exists(scene_changes_file):
        result = detect_scene_changes(video_path, vid_path, scene_threshold=0.4)
        if not result:
            print(f"Failed to detect scene changes for video {video_id}")
            return None
    else:
        print(f"Scene changes already detected: {scene_changes_file}")

    # Step 4: Generate captions (only for frames around scene changes)
    captions_file = os.path.join(captions_dir, "frame_captions.json")
    captions_sorted_file = os.path.join(captions_dir, "frame_captions_sorted.json")

    if not os.path.exists(captions_file):
        print(f"Generating captions for {video_id}...")
        try:
            # Get list of frames to caption (window around scene changes)
            frames_to_caption = get_frames_to_caption(scene_changes_file, window_size=3)
            print(f"Will caption {len(frames_to_caption)} frames around {len(json.load(open(scene_changes_file))['scene_change_frames'])} scene changes")

            # Change to captions directory for caption_frame_with_os
            original_dir = os.getcwd()
            os.chdir(vid_path)
            await caption_frame_with_os(
                frames_dir="frames",
                output_file="captions/frame_captions.json",
                max_concurrent=20,
                frames_to_caption=frames_to_caption  # Only caption specific frames
            )
            os.chdir(original_dir)

            # Sort captions
            with open(captions_file, "r") as f:
                captions = json.load(f)
            sorted_captions = sorted(captions, key=lambda x: x.split(" seconds:")[0])
            with open(captions_sorted_file, "w") as f:
                json.dump(sorted_captions, f, indent=2)
            print(f"Saved sorted captions to {captions_sorted_file}")
        except Exception as e:
            print(f"Failed to generate captions: {e}")
            os.chdir(original_dir)
            return None
    else:
        print(f"Captions already exist: {captions_file}")
        # Ensure sorted version exists
        if not os.path.exists(captions_sorted_file):
            with open(captions_file, "r") as f:
                captions = json.load(f)
            sorted_captions = sorted(captions, key=lambda x: x.split(" seconds:")[0])
            with open(captions_sorted_file, "w") as f:
                json.dump(sorted_captions, f, indent=2)
            print(f"Saved sorted captions to {captions_sorted_file}")

    # Step 4: Generate CES logs
    ces_logs_file = os.path.join(captions_dir, "CES_logs.txt")
    if not os.path.exists(ces_logs_file):
        print(f"Generating CES logs for {video_id}...")
        try:
            original_dir = os.getcwd()
            os.chdir(vid_path)
            await create_logs(
                captions_dir="captions/frame_captions_sorted.json",
                output_file="captions/CES_logs.txt",
                prompt_fct=CES_log_prompt,
                frames_dir="frames",
                model=vlm_model
            )
            os.chdir(original_dir)
        except Exception as e:
            print(f"Failed to generate CES logs: {e}")
            os.chdir(original_dir)
            return None
    else:
        print(f"CES logs already exist: {ces_logs_file}")

    # Step 5: Generate global summary
    global_summary_file = os.path.join(captions_dir, "global_summary.txt")
    if not os.path.exists(global_summary_file):
        print(f"Generating global summary for {video_id}...")
        try:
            original_dir = os.getcwd()
            os.chdir(vid_path)
            await create_logs(
                captions_dir="captions/frame_captions_sorted.json",
                output_file="captions/global_summary.txt",
                prompt_fct=global_summary_prompt,
                frames_dir="frames",
                model=vlm_model
            )
            os.chdir(original_dir)
        except Exception as e:
            print(f"Failed to generate global summary: {e}")
            os.chdir(original_dir)
            return None
    else:
        print(f"Global summary already exists: {global_summary_file}")

    # Step 6: Embed captions
    embeddings_file = os.path.join(captions_dir, "frame_captions_sorted_embeddings.jsonl")
    if not os.path.exists(embeddings_file):
        print(f"Embedding captions for {video_id}...")
        try:
            # Import embed function
            from embed_frame_captions import embed_one
            await embed_one(captions_sorted_file, embeddings_file)
        except Exception as e:
            print(f"Failed to embed captions: {e}")
            return None
    else:
        print(f"Embeddings already exist: {embeddings_file}")

    # Update metadata
    metadata["status"] = "ready"
    with open(os.path.join(vid_path, f"{video_id}.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    return vid_path


def format_videomme_question(question: str, options: List[str]) -> str:
    """
    Format VideoMME question with multiple choice options.

    Args:
        question: Question text
        options: List of 4 options

    Returns:
        Formatted question string
    """
    formatted = f"{question}\n\n"
    formatted += "Options:\n"
    for i, option in enumerate(options):
        letter = chr(65 + i)  # A, B, C, D
        formatted += f"{letter}. {option}\n"
    formatted += "\nAnswer with a single letter (A, B, C, or D)."
    return formatted


async def process_videomme_question(
    example: Dict[str, Any],
    output_dir: str,
    llm_model: str,
    vlm_model: str,
    use_critic: bool = True
) -> Dict[str, Any]:
    """
    Process a single VideoMME question through the pipeline.

    Args:
        example: VideoMME dataset example
        output_dir: Base output directory
        llm_model: LLM model name
        vlm_model: VLM model name
        use_critic: Whether to use critic module

    Returns:
        Result dictionary with predictions and metadata
    """
    video_id = example["video_id"]
    question_id = example["question_id"]
    question = example["question"]
    options = example["options"]
    ground_truth = example["answer"]

    vid_path = os.path.join(output_dir, video_id)

    # Format question with options
    formatted_question = format_videomme_question(question, options)

    # Run OS model
    print(f"\nProcessing question {question_id} for video {video_id}...")
    os_model = OSPipeline(llm_model, vlm_model)
    answers_file = os.path.join(vid_path, f"{video_id}_answers.json")

    try:
        answer = await os_query(os_model, formatted_question, question_id, vid_path, answers_file)

        if isinstance(answer, str):
            # Load from file
            with open(answers_file, "r") as f:
                answers = json.load(f)
            answer = next((a for a in answers if a.get("uid") == question_id), None)

        if not answer or not isinstance(answer, dict):
            print(f"Failed to get answer for {question_id}")
            return None

        result = {
            "video_id": video_id,
            "question_id": question_id,
            "question": question,
            "options": options,
            "ground_truth": ground_truth,
            "os_prediction": answer.get("answer", ""),
            "os_reasoning": answer.get("reasoning", ""),
            "os_frames": answer.get("evidence_frame_numbers", []),
            "correct": answer.get("answer", "").strip().upper() == ground_truth.upper(),
        }

        # Run critic if enabled
        if use_critic:
            try:
                critic = CriticPipeline(llm_model, vlm_model)
                assessment = await critic_assess(
                    critic,
                    formatted_question,
                    question_id,
                    answer.get("answer"),
                    answer.get("reasoning", ""),
                    answer.get("evidence_frame_numbers", []),
                    output_dir,
                    video_id,
                )

                result["critic_confidence"] = assessment.get("confidence", 0)
                result["critic_feedback"] = assessment.get("feedback", "")

                # Re-evaluate if confidence < 70%
                if assessment.get("confidence", 100) < 70:
                    print(f"Low confidence ({assessment.get('confidence')}%), re-evaluating...")
                    enhanced_question = create_enhanced_prompt(assessment)
                    critic_resp_model = CriticRespPipeline(llm_model, vlm_model)
                    re_eval = await critic_resp_query(
                        critic_resp_model,
                        enhanced_question,
                        question_id,
                        vid_path,
                    )

                    result["re_eval_prediction"] = re_eval.get("answer", "")
                    result["re_eval_reasoning"] = re_eval.get("reasoning", "")
                    result["final_prediction"] = re_eval.get("answer", "")
                    result["final_correct"] = re_eval.get("answer", "").strip().upper() == ground_truth.upper()
                else:
                    result["final_prediction"] = result["os_prediction"]
                    result["final_correct"] = result["correct"]

            except Exception as e:
                print(f"Critic failed for {question_id}: {e}")
                result["final_prediction"] = result["os_prediction"]
                result["final_correct"] = result["correct"]
        else:
            result["final_prediction"] = result["os_prediction"]
            result["final_correct"] = result["correct"]

        return result

    except Exception as e:
        print(f"Error processing question {question_id}: {e}")
        return None


async def run_videomme_evaluation(
    dataset_subset: str = "validation",
    output_dir: str = "./videomme_results",
    llm_model: str = "deepseek-ai/DeepSeek-V3.1",
    vlm_model: str = "meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8",
    max_videos: Optional[int] = None,
    max_questions_per_video: Optional[int] = None,
    use_critic: bool = True,
    skip_existing: bool = True
):
    """
    Run evaluation on VideoMME dataset.

    Args:
        dataset_subset: Dataset subset to use (validation, test, etc.)
        output_dir: Directory to store results
        llm_model: LLM model name
        vlm_model: VLM model name
        max_videos: Maximum number of videos to process (None = all)
        max_questions_per_video: Maximum questions per video (None = all)
        use_critic: Whether to use critic module
        skip_existing: Skip already processed videos
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print("ERROR: datasets library not found. Install with: pip install datasets")
        return

    print(f"Loading VideoMME dataset (subset: {dataset_subset})...")
    try:
        ds = load_dataset("lmms-lab/Video-MME", split=dataset_subset)
    except Exception as e:
        print(f"Failed to load dataset: {e}")
        return

    print(f"Dataset loaded: {len(ds)} examples")

    os.makedirs(output_dir, exist_ok=True)
    results = []

    # Group questions by video
    video_questions = {}
    for example in ds:
        video_id = example["video_id"]
        if video_id not in video_questions:
            video_questions[video_id] = []
        video_questions[video_id].append(example)

    print(f"Found {len(video_questions)} unique videos")

    # Limit number of videos if specified
    video_ids = list(video_questions.keys())
    if max_videos:
        video_ids = video_ids[:max_videos]
        print(f"Processing first {max_videos} videos")

    # Process each video
    for video_idx, video_id in enumerate(video_ids, 1):
        print(f"\n{'='*80}")
        print(f"Video {video_idx}/{len(video_ids)}: {video_id}")
        print(f"{'='*80}")

        examples = video_questions[video_id]
        if max_questions_per_video:
            examples = examples[:max_questions_per_video]

        print(f"Processing {len(examples)} questions for this video")

        # Get YouTube ID from first example
        youtube_id = examples[0]["videoID"]

        # Setup video directory (download, extract, caption, embed)
        vid_path = await setup_video_directory(
            video_id, youtube_id, output_dir, vlm_model, skip_existing
        )

        if not vid_path:
            print(f"Failed to setup video {video_id}, skipping...")
            continue

        # Process each question for this video
        for example in examples:
            result = await process_videomme_question(
                example, output_dir, llm_model, vlm_model, use_critic
            )

            if result:
                results.append(result)

                # Save intermediate results
                results_file = os.path.join(output_dir, "videomme_results.json")
                with open(results_file, "w") as f:
                    json.dump(results, f, indent=2)

        # Print progress
        if results:
            correct = sum(1 for r in results if r.get("final_correct", False))
            accuracy = correct / len(results) * 100
            print(f"\nProgress: {len(results)} questions processed, {correct} correct ({accuracy:.2f}%)")

    # Final statistics
    print(f"\n{'='*80}")
    print("FINAL RESULTS")
    print(f"{'='*80}")
    print(f"Total questions processed: {len(results)}")

    if results:
        os_correct = sum(1 for r in results if r.get("correct", False))
        final_correct = sum(1 for r in results if r.get("final_correct", False))

        os_accuracy = os_correct / len(results) * 100
        final_accuracy = final_correct / len(results) * 100

        print(f"OS Model Accuracy: {os_correct}/{len(results)} ({os_accuracy:.2f}%)")
        if use_critic:
            print(f"Final Accuracy (with Critic): {final_correct}/{len(results)} ({final_accuracy:.2f}%)")
            improvement = final_accuracy - os_accuracy
            print(f"Improvement: {improvement:+.2f}%")

        # Save final results
        results_file = os.path.join(output_dir, "videomme_results.json")
        summary_file = os.path.join(output_dir, "videomme_summary.json")

        summary = {
            "dataset_subset": dataset_subset,
            "total_questions": len(results),
            "os_correct": os_correct,
            "os_accuracy": os_accuracy,
            "final_correct": final_correct,
            "final_accuracy": final_accuracy,
            "llm_model": llm_model,
            "vlm_model": vlm_model,
            "use_critic": use_critic,
        }

        with open(results_file, "w") as f:
            json.dump(results, f, indent=2)

        with open(summary_file, "w") as f:
            json.dump(summary, f, indent=2)

        print(f"\nResults saved to:")
        print(f"  - {results_file}")
        print(f"  - {summary_file}")


def main():
    parser = argparse.ArgumentParser(
        description="Run VideoMME evaluation using long-context video understanding pipeline"
    )
    parser.add_argument(
        "--subset",
        default="validation",
        help="Dataset subset to use (default: validation)"
    )
    parser.add_argument(
        "--output_dir",
        default="./videomme_results",
        help="Directory to store results (default: ./videomme_results)"
    )
    parser.add_argument(
        "--llm_model",
        default="deepseek-ai/DeepSeek-V3.1",
        help="LLM model name (default: deepseek-ai/DeepSeek-V3.1)"
    )
    parser.add_argument(
        "--vlm_model",
        default="meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8",
        help="VLM model name (default: meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8)"
    )
    parser.add_argument(
        "--max_videos",
        type=int,
        default=None,
        help="Maximum number of videos to process (default: all)"
    )
    parser.add_argument(
        "--max_questions_per_video",
        type=int,
        default=None,
        help="Maximum questions per video (default: all)"
    )
    parser.add_argument(
        "--no_critic",
        action="store_true",
        help="Disable critic module (only use OS model)"
    )
    parser.add_argument(
        "--reprocess",
        action="store_true",
        help="Reprocess videos even if already processed"
    )

    args = parser.parse_args()

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    try:
        loop.run_until_complete(
            run_videomme_evaluation(
                dataset_subset=args.subset,
                output_dir=args.output_dir,
                llm_model=args.llm_model,
                vlm_model=args.vlm_model,
                max_videos=args.max_videos,
                max_questions_per_video=args.max_questions_per_video,
                use_critic=not args.no_critic,
                skip_existing=not args.reprocess,
            )
        )
    finally:
        loop.close()


if __name__ == "__main__":
    main()
