#!/usr/bin/env python3
"""
Perception Test Dataset Adapter for Long-Context Video Understanding Pipeline (OpenAI Version)

This script adapts the existing pipeline to work with the Perception Test dataset from HuggingFace.
Uses OpenAI GPT-5.1 for both text and vision tasks (most powerful OpenAI model).

Usage:
    python run_perceptiontest_openai.py --output_dir ./perceptiontest_results_openai --max_videos 10

Dataset structure:
    - video_name: Video identifier (e.g., "video_6358")
    - question: Question text
    - question_id: Question type identifier (numeric)
    - options: List of 3 answer choices
    - answer_id: Correct answer identifier (validation split only)
    - area: Question category
    - reasoning: Expected reasoning type
    - tag: Content tags

Important Notes:
    - Videos must be downloaded separately from the official Perception Test repository
    - Place videos in: {output_dir}/videos/{video_name}.mp4
    - The dataset is available at: https://github.com/deepmind/perception_test
"""

import argparse
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Any, Optional

# Import existing pipeline components (OpenAI versions)
from caption_frames_os_openai import (
    caption_frame_with_os,
    create_logs,
    CES_log_prompt,
    global_summary_prompt,
    sort_captions
)
from os_model_openai import Pipeline as OSPipeline, query_model_iterative_with_retry as os_query
from critic_model_os_openai import CriticPipeline, critic_assess
from critic_response_openai import (
    Pipeline as CriticRespPipeline,
    query_model_iterative_with_retry as critic_resp_query,
    create_enhanced_prompt,
)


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
        # Step 1: Get video FPS and duration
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
    video_name: str,
    video_file_path: str,
    output_dir: str,
    vlm_model: str,
    skip_existing: bool = True
) -> Optional[str]:
    """
    Setup video directory with all necessary preprocessing:
    1. Verify video file exists
    2. Extract frames at 1 FPS
    3. Detect scene changes
    4. Generate frame captions (around scene changes)
    5. Generate CES logs and global summary
    6. Embed captions for semantic search

    Args:
        video_name: Perception Test video identifier (e.g., "video_6358")
        video_file_path: Path to the video file
        output_dir: Base output directory
        vlm_model: VLM model name for captioning
        skip_existing: Skip if video already processed

    Returns:
        Path to video directory if successful, None otherwise
    """
    vid_path = os.path.join(output_dir, video_name)
    frames_dir = os.path.join(vid_path, "frames")
    captions_dir = os.path.join(vid_path, "captions")

    # Check if already processed
    if skip_existing:
        embeddings_file = os.path.join(captions_dir, "frame_captions_sorted_embeddings.jsonl")
        if os.path.exists(embeddings_file):
            print(f"Video {video_name} already processed, skipping...")
            return vid_path

    os.makedirs(vid_path, exist_ok=True)
    os.makedirs(captions_dir, exist_ok=True)

    # Verify video file exists
    if not os.path.exists(video_file_path):
        print(f"ERROR: Video file not found: {video_file_path}")
        print(f"Please download videos from: https://github.com/deepmind/perception_test")
        return None

    # Save video metadata
    metadata = {
        "video_name": video_name,
        "video_file": video_file_path,
        "status": "processing"
    }
    with open(os.path.join(vid_path, f"{video_name}.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    # Step 1: Extract ALL frames at 1 FPS
    if not os.path.exists(frames_dir) or len(list(Path(frames_dir).glob("frame_*.jpg"))) == 0:
        if not extract_frames_at_fps(video_file_path, frames_dir, fps=1):
            print(f"Failed to extract frames for video {video_name}")
            return None
    else:
        print(f"Frames already extracted: {frames_dir}")

    # Step 2: Detect scene changes
    scene_changes_file = os.path.join(vid_path, "scene_changes.json")
    if not os.path.exists(scene_changes_file):
        result = detect_scene_changes(video_file_path, vid_path, scene_threshold=0.4)
        if not result:
            print(f"Failed to detect scene changes for video {video_name}")
            return None
    else:
        print(f"Scene changes already detected: {scene_changes_file}")

    # Step 3: Generate captions (only for frames around scene changes)
    captions_file = os.path.join(captions_dir, "frame_captions.json")
    captions_sorted_file = os.path.join(captions_dir, "frame_captions_sorted.json")

    if not os.path.exists(captions_file):
        print(f"Generating captions for {video_name}...")
        try:
            # Change to video directory for caption_frame_with_os
            original_dir = os.getcwd()
            os.chdir(vid_path)
            await caption_frame_with_os(
                frames_dir="frames",
                output_file="captions/frame_captions.json",
                max_concurrent=20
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
        print(f"Generating CES logs for {video_name}...")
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
        print(f"Generating global summary for {video_name}...")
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
        print(f"Embedding captions for {video_name}...")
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
    with open(os.path.join(vid_path, f"{video_name}.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    return vid_path


def format_perceptiontest_question(question: str, options: List[str]) -> str:
    """
    Format Perception Test question with multiple choice options.

    Args:
        question: Question text
        options: List of 3 options (Perception Test uses 3 choices)

    Returns:
        Formatted question string
    """
    formatted = f"{question}\n\n"
    formatted += "Options:\n"
    for i, option in enumerate(options):
        letter = chr(65 + i)  # A, B, C
        formatted += f"{letter}. {option}\n"
    formatted += "\nAnswer with a single letter (A, B, or C)."
    return formatted


async def process_perceptiontest_question(
    example: Dict[str, Any],
    output_dir: str,
    videos_dir: str,
    llm_model: str,
    vlm_model: str,
    use_critic: bool = True
) -> Dict[str, Any]:
    """
    Process a single Perception Test question through the pipeline.

    Args:
        example: Perception Test dataset example
        output_dir: Base output directory for processed data
        videos_dir: Directory containing video files
        llm_model: LLM model name
        vlm_model: VLM model name
        use_critic: Whether to use critic module

    Returns:
        Result dictionary with predictions and metadata
    """
    video_name = example["video_name"]
    question = example["question"]
    options = example["options"]
    question_type = example["question_id"]

    # Generate unique question ID
    # Use the index or a hash if no unique ID exists
    question_id = f"{video_name}_q{question_type}"

    # Ground truth (only available in validation split)
    ground_truth = example.get("answer_id", None)

    vid_path = os.path.join(output_dir, video_name)

    # Format question with options
    formatted_question = format_perceptiontest_question(question, options)

    # Run OS model
    print(f"\nProcessing question {question_id} for video {video_name}...")
    os_model = OSPipeline(llm_model, vlm_model)
    answers_file = os.path.join(vid_path, f"{video_name}_answers.json")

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

        # Map letter answer to answer_id (0, 1, 2)
        answer_letter = answer.get("answer", "").strip().upper()
        predicted_id = ord(answer_letter) - 65 if answer_letter in ['A', 'B', 'C'] else None

        result = {
            "video_name": video_name,
            "question_id": question_id,
            "question_type": question_type,
            "question": question,
            "options": options,
            "os_prediction_letter": answer_letter,
            "os_prediction_id": predicted_id,
            "os_reasoning": answer.get("reasoning", ""),
            "os_frames": answer.get("evidence_frame_numbers", []),
            "area": example.get("area", ""),
            "tags": example.get("tag", []),
        }

        # Add ground truth and correctness if available
        if ground_truth is not None:
            result["ground_truth_id"] = ground_truth
            result["ground_truth_letter"] = chr(65 + int(ground_truth)) if isinstance(ground_truth, (int, str)) else None
            result["correct"] = predicted_id == int(ground_truth) if predicted_id is not None else False
        else:
            result["ground_truth_id"] = None
            result["ground_truth_letter"] = None
            result["correct"] = None

        # Run critic if enabled
        if use_critic and ground_truth is not None:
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
                    video_name,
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

                    re_eval_letter = re_eval.get("answer", "").strip().upper()
                    re_eval_id = ord(re_eval_letter) - 65 if re_eval_letter in ['A', 'B', 'C'] else None

                    result["re_eval_prediction_letter"] = re_eval_letter
                    result["re_eval_prediction_id"] = re_eval_id
                    result["re_eval_reasoning"] = re_eval.get("reasoning", "")
                    result["final_prediction_letter"] = re_eval_letter
                    result["final_prediction_id"] = re_eval_id
                    result["final_correct"] = re_eval_id == int(ground_truth) if re_eval_id is not None else False
                else:
                    result["final_prediction_letter"] = result["os_prediction_letter"]
                    result["final_prediction_id"] = result["os_prediction_id"]
                    result["final_correct"] = result["correct"]

            except Exception as e:
                print(f"Critic failed for {question_id}: {e}")
                result["final_prediction_letter"] = result["os_prediction_letter"]
                result["final_prediction_id"] = result["os_prediction_id"]
                result["final_correct"] = result["correct"]
        else:
            result["final_prediction_letter"] = result["os_prediction_letter"]
            result["final_prediction_id"] = result["os_prediction_id"]
            result["final_correct"] = result["correct"]

        return result

    except Exception as e:
        print(f"Error processing question {question_id}: {e}")
        import traceback
        traceback.print_exc()
        return None


async def run_perceptiontest_evaluation(
    dataset_config: str = "mc_question_val",
    output_dir: str = "./perceptiontest_results_openai",
    videos_dir: str = "./perceptiontest_videos",
    llm_model: str = "gpt-5.1",
    vlm_model: str = "gpt-5.1",
    max_videos: Optional[int] = None,
    max_questions_per_video: Optional[int] = None,
    use_critic: bool = True,
    skip_existing: bool = True
):
    """
    Run evaluation on Perception Test dataset.

    Args:
        dataset_config: Dataset configuration ("mc_question_val" or "mc_question")
        output_dir: Directory to store processed data and results
        videos_dir: Directory containing video files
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

    print(f"Loading Perception Test dataset (config: {dataset_config})...")
    try:
        ds = load_dataset("lmms-lab/PerceptionTest", dataset_config, split="validation")
    except Exception as e:
        print(f"Failed to load dataset: {e}")
        print("Trying alternative approach...")
        try:
            # Try loading without explicit split
            ds = load_dataset("lmms-lab/PerceptionTest", dataset_config)
            # Get the first available split
            split_name = list(ds.keys())[0]
            ds = ds[split_name]
            print(f"Loaded split: {split_name}")
        except Exception as e2:
            print(f"Failed to load dataset with alternative approach: {e2}")
            return

    print(f"Dataset loaded: {len(ds)} examples")

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(videos_dir, exist_ok=True)
    results = []

    # Group questions by video
    video_questions = {}
    for idx, example in enumerate(ds):
        video_name = example["video_name"]
        if video_name not in video_questions:
            video_questions[video_name] = []
        # Add index to track original position
        example_with_idx = dict(example)
        example_with_idx["_idx"] = idx
        video_questions[video_name].append(example_with_idx)

    print(f"Found {len(video_questions)} unique videos")

    # Filter for videos that exist on disk
    video_names = list(video_questions.keys())
    available_videos = []
    for video_name in video_names:
        video_file_path = os.path.join(videos_dir, f"{video_name}.mp4")
        if not os.path.exists(video_file_path):
            video_file_path = os.path.join(videos_dir, f"{video_name}.avi")
        if os.path.exists(video_file_path):
            available_videos.append(video_name)

    print(f"Found {len(available_videos)}/{len(video_names)} videos with downloaded files")

    # Limit number of videos if specified
    if max_videos:
        available_videos = available_videos[:max_videos]
        print(f"Processing first {max_videos} available videos")

    video_names = available_videos

    # Process each video
    for video_idx, video_name in enumerate(video_names, 1):
        print(f"\n{'='*80}")
        print(f"Video {video_idx}/{len(video_names)}: {video_name}")
        print(f"{'='*80}")

        examples = video_questions[video_name]
        if max_questions_per_video:
            examples = examples[:max_questions_per_video]

        print(f"Processing {len(examples)} questions for this video")

        # Find video file
        video_file_path = os.path.join(videos_dir, f"{video_name}.mp4")
        if not os.path.exists(video_file_path):
            # Try .avi extension
            video_file_path = os.path.join(videos_dir, f"{video_name}.avi")
            if not os.path.exists(video_file_path):
                print(f"WARNING: Video file not found for {video_name}")
                print(f"Expected: {os.path.join(videos_dir, video_name)}.mp4 or .avi")
                print(f"Please download from: https://github.com/deepmind/perception_test")
                continue

        # Setup video directory (extract, caption, embed)
        vid_path = await setup_video_directory(
            video_name, video_file_path, output_dir, vlm_model, skip_existing
        )

        if not vid_path:
            print(f"Failed to setup video {video_name}, skipping...")
            continue

        # Process each question for this video
        for example in examples:
            result = await process_perceptiontest_question(
                example, output_dir, videos_dir, llm_model, vlm_model, use_critic
            )

            if result:
                results.append(result)

                # Save intermediate results
                results_file = os.path.join(output_dir, "perceptiontest_results.json")
                with open(results_file, "w") as f:
                    json.dump(results, f, indent=2)

        # Print progress
        if results:
            results_with_gt = [r for r in results if r.get("ground_truth_id") is not None]
            if results_with_gt:
                correct = sum(1 for r in results_with_gt if r.get("final_correct", False))
                accuracy = correct / len(results_with_gt) * 100
                print(f"\nProgress: {len(results_with_gt)} questions with ground truth, {correct} correct ({accuracy:.2f}%)")

    # Final statistics
    print(f"\n{'='*80}")
    print("FINAL RESULTS")
    print(f"{'='*80}")
    print(f"Total questions processed: {len(results)}")

    if results:
        # Filter to questions with ground truth (validation split)
        results_with_gt = [r for r in results if r.get("ground_truth_id") is not None]

        if results_with_gt:
            os_correct = sum(1 for r in results_with_gt if r.get("correct", False))
            final_correct = sum(1 for r in results_with_gt if r.get("final_correct", False))

            os_accuracy = os_correct / len(results_with_gt) * 100
            final_accuracy = final_correct / len(results_with_gt) * 100

            print(f"\nQuestions with ground truth: {len(results_with_gt)}")
            print(f"OS Model Accuracy: {os_correct}/{len(results_with_gt)} ({os_accuracy:.2f}%)")
            if use_critic:
                print(f"Final Accuracy (with Critic): {final_correct}/{len(results_with_gt)} ({final_accuracy:.2f}%)")
                improvement = final_accuracy - os_accuracy
                print(f"Improvement: {improvement:+.2f}%")

        # Save final results
        results_file = os.path.join(output_dir, "perceptiontest_results.json")
        summary_file = os.path.join(output_dir, "perceptiontest_summary.json")

        summary = {
            "dataset_config": dataset_config,
            "total_questions": len(results),
            "questions_with_ground_truth": len(results_with_gt) if results_with_gt else 0,
            "os_correct": os_correct if results_with_gt else 0,
            "os_accuracy": os_accuracy if results_with_gt else 0,
            "final_correct": final_correct if results_with_gt else 0,
            "final_accuracy": final_accuracy if results_with_gt else 0,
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
        description="Run Perception Test evaluation using long-context video understanding pipeline"
    )
    parser.add_argument(
        "--config",
        default="mc_question_val",
        choices=["mc_question_val", "mc_question"],
        help="Dataset configuration: mc_question_val (validation with ground truth) or mc_question (test without ground truth)"
    )
    parser.add_argument(
        "--output_dir",
        default="./perceptiontest_results_openai",
        help="Directory to store processed data and results (default: ./perceptiontest_results_openai)"
    )
    parser.add_argument(
        "--videos_dir",
        default="./perceptiontest_videos",
        help="Directory containing video files (default: ./perceptiontest_videos)"
    )
    parser.add_argument(
        "--llm_model",
        default="gpt-5.1",
        help="LLM model name for reasoning (default: gpt-5.1)"
    )
    parser.add_argument(
        "--vlm_model",
        default="gpt-5.1",
        help="VLM model name for vision (default: gpt-5.1)"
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

    # Load and verify OpenAI API key
    try:
        with open("env.json", "r") as f:
            env_data = json.load(f)
            openai_key = env_data.get("openai_key", "")
            if openai_key:
                print(f"OpenAI API key loaded (length: {len(openai_key)})")
            else:
                print("ERROR: openai_key not found in env.json")
                sys.exit(1)
    except FileNotFoundError:
        print("ERROR: env.json not found. Please create it with your OpenAI API key.")
        sys.exit(1)

    print("="*80)
    print("Perception Test Video Understanding Pipeline (OpenAI Version)")
    print("="*80)
    print(f"\n🤖 Using OpenAI Models:")
    print(f"   Text/Reasoning: {args.llm_model}")
    print(f"   Vision: {args.vlm_model}")
    print(f"\nIMPORTANT: Please ensure you have downloaded the Perception Test videos.")
    print(f"Videos should be placed in: {args.videos_dir}/")
    print(f"Download from: https://github.com/deepmind/perception_test")
    print("="*80)

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    try:
        loop.run_until_complete(
            run_perceptiontest_evaluation(
                dataset_config=args.config,
                output_dir=args.output_dir,
                videos_dir=args.videos_dir,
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
