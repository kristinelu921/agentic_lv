# Visual Scene Change Detection using Image Embeddings

This document describes the alternative scene change detection method using visual embeddings and cosine similarity.

## Overview

Instead of using ffmpeg's pixel-based scene detection, this approach:

1. **Computes image embeddings** for all frames using CLIP (OpenAI's vision model)
2. **Calculates cosine similarity** between adjacent frame embeddings
3. **Detects scene changes** where similarity drops below threshold

## Advantages

### vs. ffmpeg Scene Detection

**Semantic Understanding:**
- CLIP embeddings capture high-level visual semantics
- Better at detecting conceptual scene changes (indoor → outdoor, person A → person B)
- Less sensitive to lighting changes or camera movements within same scene

**Consistent Across Videos:**
- Same threshold works across different video types
- More predictable behavior

**Additional Capabilities:**
- Embeddings can be used for content-based search
- Can detect subtle semantic shifts that ffmpeg might miss

### vs. Pixel-Based Methods

- **Robust to compression artifacts** - doesn't trigger on encoding artifacts
- **Semantic coherence** - groups visually similar scenes together
- **Content-aware** - understands what's in the scene, not just pixel differences

## Installation

### Required Dependencies

```bash
pip install torch torchvision pillow numpy transformers tqdm
```

For GPU support (recommended, ~10x faster):
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### Model Download

First run automatically downloads CLIP model (~350 MB):
- Model: `openai/clip-vit-base-patch32`
- Downloaded to: `~/.cache/huggingface/`

## Usage

### Basic Usage

```bash
python detect_scene_changes_visual.py /path/to/frames /path/to/output --threshold 0.85
```

### Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `frames_dir` | (required) | Directory containing `frame_*.jpg` files |
| `output_dir` | (required) | Directory to save `scene_changes_visual.json` |
| `--threshold` | 0.85 | Cosine similarity threshold (0.0-1.0) |
| `--batch_size` | 32 | Number of frames to process at once |
| `--device` | auto | Device: `auto`, `cuda`, or `cpu` |
| `--save_embeddings` | False | Save embeddings to `embeddings.npy` |
| `--save_similarities` | False | Save similarities to `similarities.npy` |

### Examples

**Default settings:**
```bash
python detect_scene_changes_visual.py ./frames ./output
```

**More sensitive (more scene changes):**
```bash
python detect_scene_changes_visual.py ./frames ./output --threshold 0.80
```

**Less sensitive (fewer scene changes):**
```bash
python detect_scene_changes_visual.py ./frames ./output --threshold 0.90
```

**Save embeddings for analysis:**
```bash
python detect_scene_changes_visual.py ./frames ./output --save_embeddings --save_similarities
```

**Use CPU (if no GPU):**
```bash
python detect_scene_changes_visual.py ./frames ./output --device cpu
```

## Output Format

### scene_changes_visual.json

```json
{
  "method": "visual_embedding",
  "model": "openai/clip-vit-base-patch32",
  "duration": 600,
  "extraction_fps": 1,
  "total_frames": 600,
  "similarity_threshold": 0.85,
  "scene_change_count": 25,
  "scene_change_frames": [1, 34, 67, 98, 145, ...],
  "scene_change_times": [0.0, 33.0, 66.0, 97.0, 144.0, ...],
  "similarity_stats": {
    "mean": 0.9234,
    "std": 0.0567,
    "min": 0.6543,
    "max": 0.9987,
    "median": 0.9312,
    "percentile_05": 0.7821,
    "percentile_10": 0.8234,
    "percentile_25": 0.8912
  }
}
```

### Optional: similarities.json

If `--save_similarities` is used:

```json
{
  "frame_pairs": [
    {
      "frame_a": 1,
      "frame_b": 2,
      "similarity": 0.9456,
      "is_scene_change": false
    },
    {
      "frame_a": 2,
      "frame_b": 3,
      "similarity": 0.9523,
      "is_scene_change": false
    },
    {
      "frame_a": 33,
      "frame_b": 34,
      "similarity": 0.7821,
      "is_scene_change": true
    }
  ],
  "stats": { ... }
}
```

## Threshold Selection

### Understanding Cosine Similarity

- **1.0**: Identical images
- **0.95-0.99**: Very similar (same scene, minor changes)
- **0.85-0.95**: Similar scene with some changes
- **0.70-0.85**: Different but related scenes
- **< 0.70**: Very different scenes

### Choosing Threshold

The script outputs similarity statistics to help choose threshold:

```
Similarity Statistics:
  mean: 0.9234
  std: 0.0567
  min: 0.6543
  max: 0.9987
  median: 0.9312
  percentile_05: 0.7821
  percentile_10: 0.8234
  percentile_25: 0.8912
```

**Guidelines:**

1. **Default (0.85)**: Good starting point for most videos
   - Detects major scene changes
   - Balances sensitivity

2. **Documentary/Interview (0.88-0.92)**: Higher threshold
   - Fewer scene changes (mostly static shots)
   - Avoids triggering on subject movements

3. **Action/Music Video (0.75-0.82)**: Lower threshold
   - More scene changes (fast cuts, dynamic content)
   - Captures quick transitions

4. **Adaptive**: Use percentile_10 or percentile_05 as threshold
   - `percentile_05`: Detects bottom 5% most different transitions
   - `percentile_10`: Detects bottom 10% most different transitions

### Threshold Examples

| Video Type | Recommended Threshold | Scene Changes (10 min) |
|------------|----------------------|------------------------|
| Static interview | 0.90 | ~10-15 |
| Documentary | 0.85 | ~20-30 |
| TV show | 0.82 | ~30-50 |
| Action movie | 0.78 | ~50-80 |
| Music video | 0.75 | ~80-120 |

## Integration with Pipeline

### Option 1: Replace ffmpeg Detection

Edit `run_videomme.py`:

```python
# Step 3: Detect scene changes (replace ffmpeg with visual)
scene_changes_file = os.path.join(vid_path, "scene_changes.json")
if not os.path.exists(scene_changes_file):
    # Use visual detection instead of ffmpeg
    import subprocess
    result = subprocess.run([
        "python", "detect_scene_changes_visual.py",
        frames_dir,
        vid_path,
        "--threshold", "0.85"
    ])

    # Rename output file
    visual_file = os.path.join(vid_path, "scene_changes_visual.json")
    os.rename(visual_file, scene_changes_file)
```

### Option 2: Use Both (Ensemble)

Combine both methods for more robust detection:

```python
def combine_scene_detections(ffmpeg_file, visual_file):
    """Combine scene changes from both methods."""
    with open(ffmpeg_file) as f:
        ffmpeg_data = json.load(f)
    with open(visual_file) as f:
        visual_data = json.load(f)

    # Union: scene change if either method detects it
    all_changes = set(ffmpeg_data['scene_change_frames'])
    all_changes.update(visual_data['scene_change_frames'])

    # Or intersection: scene change only if both detect it
    # all_changes = set(ffmpeg_data['scene_change_frames']) & set(visual_data['scene_change_frames'])

    return sorted(list(all_changes))
```

## Performance

### Speed

**GPU (NVIDIA RTX 3090):**
- ~100-150 frames/second
- 600 frames (10 min): ~4-6 seconds

**CPU (Intel i7):**
- ~10-20 frames/second
- 600 frames (10 min): ~30-60 seconds

**Memory:**
- Model: ~1 GB GPU memory
- Embeddings: ~600 frames × 512 dim × 4 bytes = ~1.2 MB

### Batch Size

Adjust `--batch_size` based on GPU memory:

| GPU Memory | Recommended Batch Size |
|------------|------------------------|
| 4 GB | 16 |
| 8 GB | 32 (default) |
| 12 GB | 64 |
| 16+ GB | 128 |

## Analysis Tools

### Visualize Similarities

```python
import numpy as np
import matplotlib.pyplot as plt
import json

# Load similarities
with open("output/similarities.json") as f:
    data = json.load(f)

similarities = [pair['similarity'] for pair in data['frame_pairs']]
is_change = [pair['is_scene_change'] for pair in data['frame_pairs']]

# Plot
plt.figure(figsize=(15, 5))
plt.plot(similarities, label='Cosine Similarity')
plt.axhline(y=0.85, color='r', linestyle='--', label='Threshold')

# Mark scene changes
changes = [i for i, c in enumerate(is_change) if c]
plt.scatter(changes, [similarities[i] for i in changes],
            color='red', s=50, label='Scene Changes', zorder=5)

plt.xlabel('Frame Pair Index')
plt.ylabel('Cosine Similarity')
plt.title('Frame-to-Frame Similarity')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('similarity_plot.png', dpi=150, bbox_inches='tight')
```

### Find Optimal Threshold

```python
import numpy as np

# Load embeddings
embeddings = np.load("output/embeddings.npy")
similarities = np.load("output/similarities.npy")

# Try different thresholds
thresholds = np.arange(0.70, 0.95, 0.05)
for thresh in thresholds:
    changes = np.sum(similarities < thresh)
    print(f"Threshold {thresh:.2f}: {changes} scene changes")

# Use elbow method
sorted_sims = np.sort(similarities)
diffs = np.diff(sorted_sims)
elbow_idx = np.argmax(diffs)
optimal_threshold = sorted_sims[elbow_idx]
print(f"\nElbow method suggests threshold: {optimal_threshold:.4f}")
```

### Compare with Ground Truth

```python
def evaluate_detection(predicted_frames, ground_truth_frames, tolerance=2):
    """
    Evaluate scene detection accuracy.

    Args:
        predicted_frames: List of detected scene change frames
        ground_truth_frames: List of actual scene change frames
        tolerance: Frames within this range count as match
    """
    true_positives = 0
    for gt_frame in ground_truth_frames:
        if any(abs(pred - gt_frame) <= tolerance for pred in predicted_frames):
            true_positives += 1

    false_positives = len(predicted_frames) - true_positives
    false_negatives = len(ground_truth_frames) - true_positives

    precision = true_positives / (true_positives + false_positives) if predicted_frames else 0
    recall = true_positives / (true_positives + false_negatives) if ground_truth_frames else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    return {
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives
    }
```

## Troubleshooting

### CUDA Out of Memory

```
RuntimeError: CUDA out of memory
```

**Solutions:**
1. Reduce batch size: `--batch_size 16` or `--batch_size 8`
2. Use CPU: `--device cpu`
3. Clear cache: `torch.cuda.empty_cache()`

### Too Slow on CPU

**Solutions:**
1. Use GPU (much faster)
2. Reduce batch size actually helps on CPU: `--batch_size 8`
3. Process subset of frames for testing

### Model Download Fails

**Solutions:**
1. Check internet connection
2. Set proxy if needed: `export HF_ENDPOINT=https://hf-mirror.com`
3. Manually download model and set `model_name = "/path/to/local/model"`

### Too Many/Few Scene Changes

**Too many:**
- Increase threshold: `--threshold 0.90` or `0.92`
- Check similarity stats - maybe video has lots of actual changes

**Too few:**
- Decrease threshold: `--threshold 0.80` or `0.75`
- Save similarities and visualize to see distribution

## Advanced Usage

### Custom Model

Use a different vision model (e.g., DINOv2):

```python
# In load_clip_model(), replace with:
from transformers import AutoModel, AutoImageProcessor

model_name = "facebook/dinov2-base"
model = AutoModel.from_pretrained(model_name).to(device)
processor = AutoImageProcessor.from_pretrained(model_name)
```

### Temporal Smoothing

Reduce false positives by requiring consistent low similarity:

```python
def detect_scene_changes_smoothed(similarities, threshold=0.85, window=3):
    """Detect scene changes with temporal smoothing."""
    scene_changes = []

    for i in range(len(similarities) - window + 1):
        # Require multiple consecutive low-similarity frames
        if all(similarities[i+j] < threshold for j in range(window)):
            scene_changes.append(i + window)  # Mark end of window
            i += window  # Skip ahead

    return scene_changes
```

### Multi-Scale Detection

Detect both major and minor scene changes:

```python
# Major changes: threshold 0.85
major_changes = detect_scene_changes(similarities, threshold=0.85)

# Minor changes: threshold 0.92
minor_changes = detect_scene_changes(similarities, threshold=0.92)

# Combine with hierarchy
hierarchical_changes = {
    "major": major_changes,
    "minor": [c for c in minor_changes if c not in major_changes]
}
```

## Comparison: ffmpeg vs Visual

| Aspect | ffmpeg | Visual (CLIP) |
|--------|--------|---------------|
| **Method** | Pixel differences | Semantic embeddings |
| **Speed** | Very fast (~5s) | Moderate (4-60s depending on device) |
| **Memory** | Low (~100 MB) | Moderate (~1-2 GB) |
| **Sensitivity** | Pixel-level | Semantic-level |
| **Best for** | Hard cuts, fades | Conceptual scene changes |
| **Artifacts** | Sensitive to compression | Robust to compression |
| **Dependencies** | ffmpeg only | PyTorch, transformers |
| **Threshold** | Video-specific | More generalizable |
| **Additional use** | None | Embeddings for search |

## References

- **CLIP Paper**: "Learning Transferable Visual Models From Natural Language Supervision" (Radford et al., 2021)
- **CLIP Model**: https://huggingface.co/openai/clip-vit-base-patch32
- **Cosine Similarity**: https://en.wikipedia.org/wiki/Cosine_similarity
- **Scene Detection Survey**: "Shot Boundary Detection: A Survey" (Hanjalic, 2002)
