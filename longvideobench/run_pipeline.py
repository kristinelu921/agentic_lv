#!/usr/bin/env python3
"""
LongVideoBench Dataset Adapter for Long-Context Video Understanding Pipeline

This script adapts the existing pipeline to work with the LongVideoBench dataset.
LongVideoBench features 6,678 human-annotated questions across 3,763 videos with subtitles.

Key differences from other benchmarks:
- Includes subtitle files for each video
- Interleaved video frames and text subtitles format
- 17 content categories with referring reasoning tasks
- Videos range from 8 seconds to 60 minutes

Usage:
    python run_longvideobench.py --output_dir ./lvb_results --subset validation --max_videos 10

Dataset structure:
    - video_id: Video identifier
    - question_id: Question identifier
    - question: Question text
    - options: List of 4 options [A, B, C, D]
    - answer: Correct answer letter
    - subtitle_path: Path to subtitle file (SRT format)
    - category: Content category
"""

import argparse
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Any, Optional
import re

# Add parent scripts directory to path for imports
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

# Import existing pipeline components
from caption_frames_os import (
    caption_frame_with_os,
    create_logs,
    CES_log_prompt,
    global_summary_prompt,
    sort_captions
)

# Import LongVideoBench-specific OS model (uses enriched embeddings)
from lvb_os_model import LVBPipeline as OSPipeline, query_model_iterative_with_retry as os_query

# Import critic components (these work with enriched embeddings too)
from critic_model_os import CriticPipeline, critic_assess
from critic_response import (
    Pipeline as CriticRespPipeline,
    query_model_iterative_with_retry as critic_resp_query,
    create_enhanced_prompt,
)


def parse_srt_file(srt_path: str) -> List[Dict[str, Any]]:
    """
    Parse SRT subtitle file into structured format.

    Args:
        srt_path: Path to SRT subtitle file

    Returns:
        List of subtitle entries with timestamps and text
    """
    if not os.path.exists(srt_path):
        print(f"Warning: Subtitle file not found: {srt_path}")
        return []

    subtitles = []

    try:
        with open(srt_path, 'r', encoding='utf-8') as f:
            content = f.read()

        # Split by double newline to get individual subtitle blocks
        blocks = re.split(r'\n\n+', content.strip())

        for block in blocks:
            lines = block.strip().split('\n')
            if len(lines) < 3:
                continue

            # First line is the index
            # Second line is timestamp
            # Remaining lines are text
            timestamp_line = lines[1]
            text = ' '.join(lines[2:])

            # Parse timestamp: 00:00:10,500 --> 00:00:13,000
            timestamp_match = re.match(
                r'(\d{2}):(\d{2}):(\d{2}),(\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2}),(\d{3})',
                timestamp_line
            )

            if timestamp_match:
                # Convert to seconds
                start_h, start_m, start_s, start_ms = map(int, timestamp_match.groups()[:4])
                end_h, end_m, end_s, end_ms = map(int, timestamp_match.groups()[4:])

                start_seconds = start_h * 3600 + start_m * 60 + start_s + start_ms / 1000
                end_seconds = end_h * 3600 + end_m * 60 + end_s + end_ms / 1000

                subtitles.append({
                    'start': start_seconds,
                    'end': end_seconds,
                    'text': text.strip()
                })

    except Exception as e:
        print(f"Error parsing SRT file {srt_path}: {e}")
        return []

    return subtitles


def integrate_subtitles_with_captions(
    captions_file: str,
    subtitle_path: str,
    output_file: str
) -> bool:
    """
    Integrate subtitles with frame captions to create enriched captions.

    Args:
        captions_file: Path to frame_captions_sorted.json
        subtitle_path: Path to SRT subtitle file
        output_file: Path to save enriched captions

    Returns:
        True if successful, False otherwise
    """
    try:
        # Load frame captions
        with open(captions_file, 'r') as f:
            captions = json.load(f)

        # Parse subtitles
        subtitles = parse_srt_file(subtitle_path)

        if not subtitles:
            print("No subtitles found, using captions only")
            # Just copy the original captions
            with open(output_file, 'w') as f:
                json.dump(captions, f, indent=2)
            return True

        # Integrate subtitles with captions
        enriched_captions = []

        for caption in captions:
            frame_path = caption.get('frame_path', '')

            # Extract frame number/timestamp
            # Expected format: frames/frame_0001.jpg where 0001 is the second
            match = re.search(r'frame_(\d{4})\.jpg', frame_path)
            if not match:
                enriched_captions.append(caption)
                continue

            frame_second = int(match.group(1))

            # Find matching subtitles for this frame
            matching_subtitles = []
            for sub in subtitles:
                # Include subtitles that overlap with this frame (1 second window)
                if sub['start'] <= frame_second <= sub['end'] or \
                   abs(sub['start'] - frame_second) <= 1 or \
                   abs(sub['end'] - frame_second) <= 1:
                    matching_subtitles.append(sub['text'])

            # Create enriched caption
            enriched_caption = caption.copy()

            if matching_subtitles:
                # Add subtitle context to the caption
                subtitle_text = ' | '.join(matching_subtitles)
                original_caption = caption.get('caption', '')
                enriched_caption['caption'] = f"{original_caption} [Subtitle: {subtitle_text}]"
                enriched_caption['has_subtitle'] = True
                enriched_caption['subtitle_text'] = subtitle_text
            else:
                enriched_caption['has_subtitle'] = False

            enriched_captions.append(enriched_caption)

        # Save enriched captions
        with open(output_file, 'w') as f:
            json.dump(enriched_captions, f, indent=2)

        print(f"Created enriched captions with {len([c for c in enriched_captions if c.get('has_subtitle')])} subtitle-enriched frames")
        return True

    except Exception as e:
        print(f"Error integrating subtitles: {e}")
        return False


def create_subtitle_summary(subtitle_path: str, output_file: str) -> bool:
    """
    Create a text summary from subtitle file for use in global context.

    Args:
        subtitle_path: Path to SRT subtitle file
        output_file: Path to save subtitle summary

    Returns:
        True if successful, False otherwise
    """
    subtitles = parse_srt_file(subtitle_path)

    if not subtitles:
        return False

    try:
        # Create a continuous text from subtitles
        subtitle_text = '\n'.join([
            f"[{int(sub['start'])}s-{int(sub['end'])}s]: {sub['text']}"
            for sub in subtitles
        ])

        with open(output_file, 'w') as f:
            f.write("=== SUBTITLE TRANSCRIPT ===\n\n")
            f.write(subtitle_text)

        return True

    except Exception as e:
        print(f"Error creating subtitle summary: {e}")
        return False


def extract_frames_ffmpeg(video_path: str, frames_dir: str, fps: int = 1) -> bool:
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
        # Check if ffmpeg is installed
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("ERROR: ffmpeg not found. Install with: sudo apt-get install ffmpeg")
        return False

    os.makedirs(frames_dir, exist_ok=True)

    try:
        # Extract frames at specified FPS
        # Output format: frame_0001.jpg, frame_0002.jpg, etc. (4-digit zero-padded frame numbers)
        output_pattern = os.path.join(frames_dir, "frame_%04d.jpg")

        cmd = [
            "ffmpeg",
            "-i", video_path,
            "-vf", f"fps={fps}",
            "-q:v", "2",  # High quality
            output_pattern,
            "-y"  # Overwrite existing files
        ]

        print(f"Extracting frames from {video_path} at {fps} FPS...")
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)

        if result.returncode != 0:
            print(f"Frame extraction failed: {result.stderr}")
            return False

        # Check if frames were created
        frame_count = len(list(Path(frames_dir).glob("frame_*.jpg")))
        print(f"Extracted {frame_count} frames")
        return frame_count > 0

    except subprocess.TimeoutExpired:
        print("Frame extraction timed out")
        return False
    except Exception as e:
        print(f"Error extracting frames: {e}")
        return False


async def setup_video_directory(
    video_id: str,
    video_path: str,
    subtitle_path: str,
    output_dir: str,
    vlm_model: str,
    skip_existing: bool = True
) -> Optional[str]:
    """
    Setup video directory with all necessary preprocessing including subtitles:
    1. Copy/link video file
    2. Extract frames at 1 FPS
    3. Generate frame captions
    4. Integrate subtitles with captions
    5. Generate CES logs and global summary (with subtitle context)
    6. Embed enriched captions for semantic search

    Args:
        video_id: LongVideoBench video identifier
        video_path: Path to video file
        subtitle_path: Path to subtitle file (SRT)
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
        embeddings_file = os.path.join(captions_dir, "frame_captions_enriched_embeddings.jsonl")
        if os.path.exists(embeddings_file):
            print(f"Video {video_id} already processed, skipping...")
            return vid_path

    os.makedirs(vid_path, exist_ok=True)
    os.makedirs(captions_dir, exist_ok=True)

    # Save video metadata
    metadata = {
        "video_id": video_id,
        "video_path": video_path,
        "subtitle_path": subtitle_path,
        "status": "processing"
    }
    with open(os.path.join(vid_path, f"{video_id}.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    # Step 1: Extract frames
    if not os.path.exists(frames_dir) or len(list(Path(frames_dir).glob("frame_*.jpg"))) == 0:
        if not extract_frames_ffmpeg(video_path, frames_dir, fps=1):
            print(f"Failed to extract frames for video {video_id}")
            return None
    else:
        print(f"Frames already extracted: {frames_dir}")

    # Step 2: Generate frame captions
    captions_file = os.path.join(captions_dir, "frame_captions.json")
    captions_sorted_file = os.path.join(captions_dir, "frame_captions_sorted.json")

    if not os.path.exists(captions_file):
        print(f"Generating captions for {video_id}...")
        try:
            original_dir = os.getcwd()
            os.chdir(vid_path)
            await caption_frame_with_os(
                frames_dir="frames",
                output_file="captions/frame_captions.json",
                max_concurrent=20
            )
            os.chdir(original_dir)

            # Sort captions
            sort_captions(vid_path)
        except Exception as e:
            print(f"Failed to generate captions: {e}")
            os.chdir(original_dir)
            return None
    else:
        print(f"Captions already exist: {captions_file}")
        # Ensure sorted version exists
        if not os.path.exists(captions_sorted_file):
            sort_captions(vid_path)

    # Step 3: Integrate subtitles with captions
    enriched_captions_file = os.path.join(captions_dir, "frame_captions_enriched.json")
    if not os.path.exists(enriched_captions_file):
        print(f"Integrating subtitles for {video_id}...")
        if not integrate_subtitles_with_captions(
            captions_sorted_file,
            subtitle_path,
            enriched_captions_file
        ):
            print(f"Failed to integrate subtitles for {video_id}")
            return None
    else:
        print(f"Enriched captions already exist: {enriched_captions_file}")

    # Step 4: Create subtitle summary
    subtitle_summary_file = os.path.join(captions_dir, "subtitle_summary.txt")
    if not os.path.exists(subtitle_summary_file):
        print(f"Creating subtitle summary for {video_id}...")
        create_subtitle_summary(subtitle_path, subtitle_summary_file)

    # Step 5: Generate CES logs (using enriched captions)
    ces_logs_file = os.path.join(captions_dir, "CES_logs.txt")
    if not os.path.exists(ces_logs_file):
        print(f"Generating CES logs for {video_id}...")
        try:
            original_dir = os.getcwd()
            os.chdir(vid_path)
            await create_logs(
                captions_dir="captions/frame_captions_enriched.json",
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

    # Step 6: Generate global summary (with subtitle context)
    global_summary_file = os.path.join(captions_dir, "global_summary.txt")
    if not os.path.exists(global_summary_file):
        print(f"Generating global summary for {video_id}...")
        try:
            original_dir = os.getcwd()
            os.chdir(vid_path)
            await create_logs(
                captions_dir="captions/frame_captions_enriched.json",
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

    # Step 7: Embed enriched captions
    embeddings_file = os.path.join(captions_dir, "frame_captions_enriched_embeddings.jsonl")
    if not os.path.exists(embeddings_file):
        print(f"Embedding enriched captions for {video_id}...")
        try:
            from embed_frame_captions import main as embed_main
            import sys
            old_argv = sys.argv
            sys.argv = ['embed_frame_captions.py', enriched_captions_file, embeddings_file]
            embed_main()
            sys.argv = old_argv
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


def format_longvideobench_question(question: str, options: List[str]) -> str:
    """
    Format LongVideoBench question with multiple choice options.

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


async def process_longvideobench_question(
    example: Dict[str, Any],
    output_dir: str,
    llm_model: str,
    vlm_model: str,
    use_critic: bool = True
) -> Dict[str, Any]:
    """
    Process a single LongVideoBench question through the pipeline.

    Args:
        example: LongVideoBench dataset example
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
    options = example.get("options", [])
    ground_truth = example.get("answer", "")
    category = example.get("category", "unknown")

    vid_path = os.path.join(output_dir, video_id)

    # Format question with options
    formatted_question = format_longvideobench_question(question, options)

    # Run OS model
    print(f"\nProcessing question {question_id} for video {video_id} (category: {category})...")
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
            "category": category,
            "ground_truth": ground_truth,
            "os_prediction": answer.get("answer", ""),
            "os_reasoning": answer.get("reasoning", ""),
            "os_frames": answer.get("evidence_frame_numbers", []),
            "correct": answer.get("answer", "").strip().upper() == ground_truth.upper() if ground_truth else None,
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
                    result["final_correct"] = re_eval.get("answer", "").strip().upper() == ground_truth.upper() if ground_truth else None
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


async def run_longvideobench_evaluation(
    dataset_path: str,
    annotation_file: str = "lvb_val.json",
    output_dir: str = "./lvb_results",
    llm_model: str = "deepseek-ai/DeepSeek-V3.1",
    vlm_model: str = "meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8",
    max_videos: Optional[int] = None,
    use_critic: bool = True,
    skip_existing: bool = True
) -> Dict[str, Any]:
    """
    Run evaluation on LongVideoBench dataset.

    Args:
        dataset_path: Path to LongVideoBench dataset directory
        annotation_file: Name of annotation file (lvb_val.json or lvb_test_wo_gt.json)
        output_dir: Output directory for results
        llm_model: LLM model name
        vlm_model: VLM model name
        max_videos: Maximum number of videos to process (None for all)
        use_critic: Whether to use critic module
        skip_existing: Skip already processed videos

    Returns:
        Dictionary with evaluation metrics
    """
    os.makedirs(output_dir, exist_ok=True)

    # Load annotations
    annotation_path = os.path.join(dataset_path, annotation_file)
    if not os.path.exists(annotation_path):
        print(f"ERROR: Annotation file not found: {annotation_path}")
        return {}

    print(f"Loading annotations from {annotation_path}...")
    with open(annotation_path, 'r') as f:
        annotations = json.load(f)

    print(f"Loaded {len(annotations)} examples from LongVideoBench")

    # Group by video_id
    videos_data = {}
    for ann in annotations:
        video_id = ann.get("video_id", "")
        if video_id not in videos_data:
            videos_data[video_id] = {
                "video_path": os.path.join(dataset_path, "videos", f"{video_id}.mp4"),
                "subtitle_path": os.path.join(dataset_path, "subtitles", f"{video_id}.srt"),
                "questions": []
            }
        videos_data[video_id]["questions"].append(ann)

    print(f"Processing {len(videos_data)} unique videos")

    if max_videos:
        video_ids = list(videos_data.keys())[:max_videos]
        videos_data = {k: v for k, v in videos_data.items() if k in video_ids}
        print(f"Limited to {max_videos} videos")

    # Step 1: Setup all video directories
    print("\n" + "="*80)
    print("PHASE 1: Setting up video directories")
    print("="*80)

    for i, (video_id, video_info) in enumerate(videos_data.items(), 1):
        print(f"\n[{i}/{len(videos_data)}] Setting up video {video_id}...")
        vid_path = await setup_video_directory(
            video_id=video_id,
            video_path=video_info["video_path"],
            subtitle_path=video_info["subtitle_path"],
            output_dir=output_dir,
            vlm_model=vlm_model,
            skip_existing=skip_existing
        )

        if not vid_path:
            print(f"Failed to setup video {video_id}, skipping...")
            del videos_data[video_id]

    # Step 2: Process all questions
    print("\n" + "="*80)
    print("PHASE 2: Processing questions")
    print("="*80)

    all_results = []
    total_questions = sum(len(v["questions"]) for v in videos_data.values())

    question_count = 0
    for video_id, video_info in videos_data.items():
        for question_data in video_info["questions"]:
            question_count += 1
            print(f"\n[{question_count}/{total_questions}] Processing question...")

            result = await process_longvideobench_question(
                example=question_data,
                output_dir=output_dir,
                llm_model=llm_model,
                vlm_model=vlm_model,
                use_critic=use_critic
            )

            if result:
                all_results.append(result)

    # Step 3: Calculate metrics
    print("\n" + "="*80)
    print("PHASE 3: Calculating metrics")
    print("="*80)

    # Overall metrics
    os_correct = sum(1 for r in all_results if r.get("correct") is True)
    final_correct = sum(1 for r in all_results if r.get("final_correct") is True)
    total_with_gt = sum(1 for r in all_results if r.get("ground_truth"))

    metrics = {
        "total_questions": len(all_results),
        "total_with_ground_truth": total_with_gt,
        "os_correct": os_correct,
        "os_accuracy": (os_correct / total_with_gt * 100) if total_with_gt > 0 else 0,
        "final_correct": final_correct,
        "final_accuracy": (final_correct / total_with_gt * 100) if total_with_gt > 0 else 0,
        "improvement": ((final_correct - os_correct) / total_with_gt * 100) if total_with_gt > 0 else 0,
    }

    # Per-category metrics
    categories = set(r.get("category", "unknown") for r in all_results)
    category_metrics = {}

    for category in categories:
        cat_results = [r for r in all_results if r.get("category") == category]
        cat_with_gt = [r for r in cat_results if r.get("ground_truth")]

        if cat_with_gt:
            cat_os_correct = sum(1 for r in cat_with_gt if r.get("correct") is True)
            cat_final_correct = sum(1 for r in cat_with_gt if r.get("final_correct") is True)

            category_metrics[category] = {
                "total": len(cat_results),
                "os_accuracy": cat_os_correct / len(cat_with_gt) * 100,
                "final_accuracy": cat_final_correct / len(cat_with_gt) * 100,
            }

    metrics["category_metrics"] = category_metrics

    # Save results
    results_file = os.path.join(output_dir, "longvideobench_results.json")
    with open(results_file, "w") as f:
        json.dump({
            "metrics": metrics,
            "results": all_results
        }, f, indent=2)

    print(f"\nResults saved to {results_file}")

    # Print summary
    print("\n" + "="*80)
    print("EVALUATION SUMMARY")
    print("="*80)
    print(f"Total questions: {metrics['total_questions']}")
    print(f"Questions with ground truth: {metrics['total_with_ground_truth']}")
    print(f"\nOS Model (ReACT only):")
    print(f"  Correct: {metrics['os_correct']}/{metrics['total_with_ground_truth']}")
    print(f"  Accuracy: {metrics['os_accuracy']:.2f}%")
    print(f"\nFinal (with Critic):")
    print(f"  Correct: {metrics['final_correct']}/{metrics['total_with_ground_truth']}")
    print(f"  Accuracy: {metrics['final_accuracy']:.2f}%")
    print(f"  Improvement: {metrics['improvement']:+.2f}%")

    print(f"\nPer-category results:")
    for category, cat_metrics in category_metrics.items():
        print(f"  {category}:")
        print(f"    Questions: {cat_metrics['total']}")
        print(f"    OS Accuracy: {cat_metrics['os_accuracy']:.2f}%")
        print(f"    Final Accuracy: {cat_metrics['final_accuracy']:.2f}%")

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Run LongVideoBench evaluation")
    parser.add_argument(
        "--dataset_path",
        type=str,
        required=True,
        help="Path to LongVideoBench dataset directory"
    )
    parser.add_argument(
        "--annotation_file",
        type=str,
        default="lvb_val.json",
        help="Annotation file name (default: lvb_val.json)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./lvb_results",
        help="Output directory for results (default: ./lvb_results)"
    )
    parser.add_argument(
        "--llm_model",
        type=str,
        default="deepseek-ai/DeepSeek-V3.1",
        help="LLM model name (default: deepseek-ai/DeepSeek-V3.1)"
    )
    parser.add_argument(
        "--vlm_model",
        type=str,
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
        "--no_critic",
        action="store_true",
        help="Disable critic module (only run OS model)"
    )
    parser.add_argument(
        "--no_skip",
        action="store_true",
        help="Don't skip already processed videos"
    )

    args = parser.parse_args()

    asyncio.run(run_longvideobench_evaluation(
        dataset_path=args.dataset_path,
        annotation_file=args.annotation_file,
        output_dir=args.output_dir,
        llm_model=args.llm_model,
        vlm_model=args.vlm_model,
        max_videos=args.max_videos,
        use_critic=not args.no_critic,
        skip_existing=not args.no_skip
    ))


if __name__ == "__main__":
    main()
