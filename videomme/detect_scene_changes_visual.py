#!/usr/bin/env python3
"""
Visual Scene Change Detection using Image Embeddings

This script detects scene changes by:
1. Computing image embeddings for all frames using CLIP
2. Calculating cosine similarity between adjacent frames
3. Identifying scene changes where similarity drops below threshold

Unlike ffmpeg's pixel-based detection, this uses semantic visual embeddings
which can capture higher-level scene changes.

Usage:
    python detect_scene_changes_visual.py /path/to/frames_dir /path/to/output_dir --threshold 0.85

Requirements:
    pip install torch torchvision pillow numpy transformers
"""

import argparse
import json
import os
from pathlib import Path
from typing import List, Tuple, Optional
import numpy as np
from PIL import Image
import torch
from tqdm import tqdm


def load_clip_model(device: str = "cuda" if torch.cuda.is_available() else "cpu"):
    """
    Load CLIP model for image embeddings.

    Args:
        device: Device to run model on ("cuda" or "cpu")

    Returns:
        model, processor, device
    """
    try:
        from transformers import CLIPProcessor, CLIPModel
    except ImportError:
        raise ImportError(
            "transformers library required. Install with: pip install transformers"
        )

    print(f"Loading CLIP model on {device}...")
    model_name = "openai/clip-vit-base-patch32"

    model = CLIPModel.from_pretrained(model_name).to(device)
    processor = CLIPProcessor.from_pretrained(model_name)

    model.eval()  # Set to evaluation mode
    print(f"Model loaded successfully on {device}")

    return model, processor, device


def compute_image_embedding(
    image_path: str,
    model,
    processor,
    device: str
) -> np.ndarray:
    """
    Compute embedding for a single image.

    Args:
        image_path: Path to image file
        model: CLIP model
        processor: CLIP processor
        device: Device to run on

    Returns:
        Normalized embedding vector (numpy array)
    """
    # Load and preprocess image
    image = Image.open(image_path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt").to(device)

    # Get image embedding
    with torch.no_grad():
        image_features = model.get_image_features(**inputs)

    # Normalize embedding
    image_features = image_features / image_features.norm(dim=-1, keepdim=True)

    return image_features.cpu().numpy()[0]


def compute_frame_embeddings(
    frames_dir: str,
    model,
    processor,
    device: str,
    batch_size: int = 32
) -> Tuple[List[str], np.ndarray]:
    """
    Compute embeddings for all frames in directory.

    Args:
        frames_dir: Directory containing frame images
        model: CLIP model
        processor: CLIP processor
        device: Device to run on
        batch_size: Number of frames to process at once

    Returns:
        frame_paths: List of frame paths in order
        embeddings: Array of shape (num_frames, embedding_dim)
    """
    frames_path = Path(frames_dir)
    frame_files = sorted(frames_path.glob("frame_*.jpg"))

    if len(frame_files) == 0:
        raise ValueError(f"No frame_*.jpg files found in {frames_dir}")

    print(f"Found {len(frame_files)} frames")
    print("Computing embeddings...")

    embeddings = []
    frame_paths = []

    # Process in batches
    for i in tqdm(range(0, len(frame_files), batch_size)):
        batch_files = frame_files[i:i + batch_size]

        # Load batch of images
        images = [Image.open(str(f)).convert("RGB") for f in batch_files]

        # Process batch
        inputs = processor(images=images, return_tensors="pt", padding=True).to(device)

        # Get embeddings
        with torch.no_grad():
            image_features = model.get_image_features(**inputs)

        # Normalize
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        embeddings.append(image_features.cpu().numpy())
        frame_paths.extend([str(f) for f in batch_files])

    # Concatenate all batches
    embeddings = np.concatenate(embeddings, axis=0)

    print(f"Computed embeddings: shape {embeddings.shape}")

    return frame_paths, embeddings


def compute_cosine_similarities(embeddings: np.ndarray) -> np.ndarray:
    """
    Compute cosine similarity between adjacent frames.

    Args:
        embeddings: Array of shape (num_frames, embedding_dim)

    Returns:
        similarities: Array of shape (num_frames - 1,) containing
                     similarity between frame[i] and frame[i+1]
    """
    similarities = []

    for i in range(len(embeddings) - 1):
        # Cosine similarity (already normalized, so just dot product)
        sim = np.dot(embeddings[i], embeddings[i + 1])
        similarities.append(sim)

    return np.array(similarities)


def detect_scene_changes(
    similarities: np.ndarray,
    threshold: float = 0.85
) -> List[int]:
    """
    Detect scene changes based on similarity drops.

    Args:
        similarities: Array of cosine similarities between adjacent frames
        threshold: Similarity threshold (scene change if similarity < threshold)
                  Range: 0.0 to 1.0
                  Lower = more sensitive (more scene changes detected)
                  Higher = less sensitive (fewer scene changes detected)

    Returns:
        scene_change_frames: List of frame numbers where scene changes occur
                            (frame numbers are 1-indexed)
    """
    scene_change_frames = []

    # First frame is always a scene boundary
    scene_change_frames.append(1)

    # Find frames where similarity drops below threshold
    for i, sim in enumerate(similarities):
        if sim < threshold:
            # Frame i+2 because:
            # - similarities[i] = similarity between frame i and frame i+1
            # - we want the frame number where the NEW scene starts
            # - frame numbers are 1-indexed
            frame_num = i + 2
            scene_change_frames.append(frame_num)

    return scene_change_frames


def analyze_similarities(similarities: np.ndarray) -> dict:
    """
    Analyze similarity distribution for threshold selection.

    Args:
        similarities: Array of cosine similarities

    Returns:
        stats: Dictionary with statistics
    """
    return {
        "mean": float(np.mean(similarities)),
        "std": float(np.std(similarities)),
        "min": float(np.min(similarities)),
        "max": float(np.max(similarities)),
        "median": float(np.median(similarities)),
        "percentile_05": float(np.percentile(similarities, 5)),
        "percentile_10": float(np.percentile(similarities, 10)),
        "percentile_25": float(np.percentile(similarities, 25)),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Detect scene changes using visual embeddings and cosine similarity"
    )
    parser.add_argument(
        "frames_dir",
        help="Directory containing frame_*.jpg files"
    )
    parser.add_argument(
        "output_dir",
        help="Directory to save scene_changes_visual.json"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.85,
        help="Cosine similarity threshold for scene change detection (default: 0.85). "
             "Lower = more sensitive, higher = less sensitive. Range: 0.0-1.0"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Batch size for embedding computation (default: 32)"
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Device to run on (default: auto)"
    )
    parser.add_argument(
        "--save_embeddings",
        action="store_true",
        help="Save embeddings to embeddings.npy file (useful for analysis)"
    )
    parser.add_argument(
        "--save_similarities",
        action="store_true",
        help="Save similarity scores to similarities.npy file (useful for analysis)"
    )

    args = parser.parse_args()

    # Set device
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    print(f"Using device: {device}")

    # Load model
    model, processor, device = load_clip_model(device)

    # Compute embeddings
    frame_paths, embeddings = compute_frame_embeddings(
        args.frames_dir,
        model,
        processor,
        device,
        batch_size=args.batch_size
    )

    # Compute similarities
    print("\nComputing cosine similarities between adjacent frames...")
    similarities = compute_cosine_similarities(embeddings)

    # Analyze similarity distribution
    print("\nSimilarity Statistics:")
    stats = analyze_similarities(similarities)
    for key, value in stats.items():
        print(f"  {key}: {value:.4f}")

    print(f"\nUsing threshold: {args.threshold}")
    print("Tip: If too many/few scene changes, adjust --threshold:")
    print("  - Lower threshold (e.g., 0.80) = more sensitive (more scene changes)")
    print("  - Higher threshold (e.g., 0.90) = less sensitive (fewer scene changes)")

    # Detect scene changes
    scene_change_frames = detect_scene_changes(similarities, threshold=args.threshold)

    # Convert frame numbers to timestamps (assuming 1 FPS extraction)
    scene_change_times = [float(frame_num - 1) for frame_num in scene_change_frames]

    print(f"\nDetected {len(scene_change_frames)} scene changes")
    print(f"Scene changes at frames: {scene_change_frames[:10]}{'...' if len(scene_change_frames) > 10 else ''}")

    # Get video duration (last frame time)
    duration = len(frame_paths)  # Assuming 1 FPS

    # Prepare output data
    output_data = {
        "method": "visual_embedding",
        "model": "openai/clip-vit-base-patch32",
        "duration": duration,
        "extraction_fps": 1,
        "total_frames": len(frame_paths),
        "similarity_threshold": args.threshold,
        "scene_change_count": len(scene_change_frames),
        "scene_change_frames": scene_change_frames,
        "scene_change_times": scene_change_times,
        "similarity_stats": stats
    }

    # Save to JSON
    os.makedirs(args.output_dir, exist_ok=True)
    output_file = os.path.join(args.output_dir, "scene_changes_visual.json")

    with open(output_file, 'w') as f:
        json.dump(output_data, f, indent=2)

    print(f"\nScene changes saved to: {output_file}")

    # Optionally save embeddings
    if args.save_embeddings:
        embeddings_file = os.path.join(args.output_dir, "embeddings.npy")
        np.save(embeddings_file, embeddings)
        print(f"Embeddings saved to: {embeddings_file}")

    # Optionally save similarities
    if args.save_similarities:
        similarities_file = os.path.join(args.output_dir, "similarities.npy")
        np.save(similarities_file, similarities)
        print(f"Similarities saved to: {similarities_file}")

        # Also save as JSON for easy inspection
        similarities_json = os.path.join(args.output_dir, "similarities.json")
        with open(similarities_json, 'w') as f:
            json.dump({
                "frame_pairs": [
                    {
                        "frame_a": i + 1,
                        "frame_b": i + 2,
                        "similarity": float(sim),
                        "is_scene_change": sim < args.threshold
                    }
                    for i, sim in enumerate(similarities)
                ],
                "stats": stats
            }, f, indent=2)
        print(f"Similarities (JSON) saved to: {similarities_json}")

    print("\nDone!")


if __name__ == "__main__":
    main()
