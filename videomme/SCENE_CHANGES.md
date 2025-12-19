# Selective Frame Captioning with Scene Change Detection

This document explains the efficient frame captioning approach that combines full frame extraction with selective captioning around scene changes.

## Overview

The VideoMME pipeline uses an intelligent captioning strategy:

1. **Extract ALL frames** at 1 FPS (keeps every frame available)
2. **Detect scene changes** using ffmpeg's scene detection filter
3. **Caption only frames around scene changes** (e.g., 3 frames before + 3 frames after)

This approach balances efficiency with completeness - you have all frames available for VLM queries, but only caption the important transitions.

## Benefits

- **Efficient**: Caption only ~10-30% of frames (around scene changes) instead of all frames
- **Complete**: All frames still available for VLM queries during reasoning
- **Semantic**: Focuses captioning on meaningful visual transitions
- **Flexible**: Adjustable window size and scene detection threshold

## How It Works

### Step 1: Extract All Frames (1 FPS)

All frames are extracted at 1 frame per second:

```
frames/
├── frame_0001.jpg  # 0 seconds
├── frame_0002.jpg  # 1 second
├── frame_0003.jpg  # 2 seconds
└── ...
```

### Step 2: Detect Scene Changes

ffmpeg analyzes the video and detects frames where major visual changes occur:

```json
{
  "scene_change_frames": [1, 45, 92, 150, 203, ...],
  "scene_change_times": [0.0, 44.5, 91.8, 149.2, 202.5, ...]
}
```

### Step 3: Caption Window Around Changes

For each scene change, caption a window of frames (default: 3 before + 3 after):

**Example:** Scene change at frame 100
- Captions frames: 97, 98, 99, **100**, 101, 102, 103
- Total: 7 frames per scene change

**For video with 20 scene changes:**
- Total frames: 600 (10 minutes @ 1 FPS)
- Frames captioned: ~140 (20 scene changes × 7 frames)
- Efficiency: 77% reduction in captioning cost

## File Structure

### scene_changes.json

Located at `<video_dir>/scene_changes.json`:

```json
{
  "video_fps": 24.0,
  "duration": 600.5,
  "extraction_fps": 1,
  "scene_threshold": 0.4,
  "scene_change_count": 20,
  "scene_change_frames": [1, 45, 92, 150, 203, 267, ...],
  "scene_change_times": [0.0, 44.5, 91.8, 149.2, 202.5, 266.3, ...]
}
```

### Field Descriptions

- `video_fps`: Original video frame rate
- `duration`: Video duration in seconds
- `extraction_fps`: Frame extraction rate (always 1 for this pipeline)
- `scene_threshold`: Scene detection sensitivity (0.0-1.0)
- `scene_change_count`: Number of scene changes detected
- `scene_change_frames`: List of frame numbers where changes occur
- `scene_change_times`: List of timestamps (seconds) where changes occur

### frame_captions.json

Standard frame-based caption format (string format):

```json
[
  "frames/frame_0001 seconds: A person stands in an empty room",
  "frames/frame_0044 seconds: The person starts walking toward the door",
  "frames/frame_0045 seconds: The scene cuts to a different location outdoors",
  "frames/frame_0046 seconds: The person is now walking in a park",
  ...
]
```

Only frames around scene changes are captioned (saves ~70-90% of captioning costs).

## Configuration

### Scene Detection Threshold

Adjust sensitivity in `setup_video_directory()`:

```python
# More sensitive (more scene changes detected)
detect_scene_changes(video_path, vid_path, scene_threshold=0.3)

# Default sensitivity
detect_scene_changes(video_path, vid_path, scene_threshold=0.4)

# Less sensitive (fewer scene changes)
detect_scene_changes(video_path, vid_path, scene_threshold=0.5)
```

**Threshold Guidelines:**
- **0.2-0.3**: Very sensitive - detects subtle changes, more scene changes
- **0.4-0.5**: Balanced - good for most videos (default: 0.4)
- **0.6-0.8**: Less sensitive - only major cuts and transitions

### Caption Window Size

Adjust number of frames before/after each scene change:

```python
# Window size = 3 (default): captions 7 frames per scene change
frames_to_caption = get_frames_to_caption(scene_changes_file, window_size=3)

# Window size = 5: captions 11 frames per scene change (more context)
frames_to_caption = get_frames_to_caption(scene_changes_file, window_size=5)

# Window size = 1: captions 3 frames per scene change (very efficient)
frames_to_caption = get_frames_to_caption(scene_changes_file, window_size=1)
```

## Usage Examples

### Basic Usage (Automatic)

The pipeline automatically detects scene changes and captions around them:

```bash
python run_videomme.py --max_videos 5 --output_dir ./results
```

### Custom Configuration

Edit `run_videomme.py` to adjust parameters:

```python
# In setup_video_directory():

# Step 3: Detect scene changes
result = detect_scene_changes(
    video_path,
    vid_path,
    scene_threshold=0.3  # More sensitive
)

# Step 4: Generate captions
frames_to_caption = get_frames_to_caption(
    scene_changes_file,
    window_size=5  # Larger window
)
```

### Programmatic Access

```python
import json
from run_videomme import get_frames_to_caption

# Load scene changes
with open("video_dir/scene_changes.json", "r") as f:
    scene_data = json.load(f)

print(f"Detected {scene_data['scene_change_count']} scene changes")
print(f"At frames: {scene_data['scene_change_frames']}")

# Get frames to caption
frames_to_caption = get_frames_to_caption("video_dir/scene_changes.json", window_size=3)
print(f"Will caption {len(frames_to_caption)} frames")
```

## Performance

### Efficiency Comparison

For a 10-minute video (600 frames @ 1 FPS):

| Scenario | Scene Changes | Window Size | Frames Captioned | Reduction |
|----------|--------------|-------------|------------------|-----------|
| All frames | N/A | N/A | 600 | 0% |
| Static interview | 10 | 3 | 70 | 88% |
| Documentary | 20 | 3 | 140 | 77% |
| Action movie | 40 | 3 | 280 | 53% |
| Music video | 60 | 3 | 420 | 30% |

### Cost Savings

**API Costs (typical):**
- VLM caption per frame: $0.002-0.005
- 600 frames (all): $1.20-$3.00
- 140 frames (selective): $0.28-$0.70
- **Savings: 77% reduction**

**Processing Time:**
- Proportional to frames captioned
- Scene detection: ~5-30 seconds (one-time)
- Net time savings: 70-90%

## Directory Structure

```
<video_id>/
├── <video_id>.json              # Video metadata
├── <video_id>.mp4               # Downloaded video
├── scene_changes.json           # Scene change frame numbers
├── frames/
│   ├── frame_0001.jpg           # All frames at 1 FPS
│   ├── frame_0002.jpg
│   ├── ...
│   └── frame_0600.jpg
└── captions/
    ├── frame_captions.json      # Captions for ~70-140 frames (around changes)
    ├── frame_captions_sorted.json
    ├── frame_captions_sorted_embeddings.jsonl
    ├── CES_logs.txt
    └── global_summary.txt
```

## Advantages Over Other Approaches

### vs. Captioning All Frames
- **70-90% cost reduction**
- **Same quality** - captures all important transitions
- All frames still available for VLM queries

### vs. Fixed Interval Sampling
- **Semantic alignment** - captions are at meaningful transitions
- **Better coverage** - doesn't miss important scene changes
- **Context aware** - frames before/after change provide transition context

### vs. Only Scene Change Frames
- **Better context** - window provides before/after information
- **Smoother transitions** - captures lead-up and follow-through
- **More robust** - less sensitive to single-frame detection errors

## Troubleshooting

### Too Many/Few Scene Changes

**Too many (fragmented):**
- Increase threshold: `scene_threshold=0.5` or `0.6`
- Check video quality (compressed videos may have artifacts)

**Too few (missing changes):**
- Decrease threshold: `scene_threshold=0.3` or `0.2`
- Verify video has actual scene changes

### Scene Detection Fails

```
ERROR: ffmpeg/ffprobe not found
```

**Solution:**
```bash
# Ubuntu/Debian
sudo apt-get update && sudo apt-get install -y ffmpeg

# macOS
brew install ffmpeg
```

### Not Enough Captions

If you need more caption coverage:
- Increase window size: `window_size=5` or `10`
- Decrease threshold: More scene changes = more captions
- Fall back to captioning all frames: `frames_to_caption=None`

## Implementation Details

### Scene Detection Algorithm

Uses ffmpeg's `select` filter:

```bash
ffmpeg -i video.mp4 \
  -vf "select='gt(scene,0.4)',showinfo" \
  -vsync vfr \
  -f null -
```

- Compares consecutive frames
- Triggers on visual similarity < threshold
- Outputs frame timestamps via `showinfo`

### Frame Number Calculation

Scene change times are converted to frame numbers:

```python
# Assuming 1 FPS extraction
# Frame 1 = 0s, Frame 2 = 1s, etc.
frame_number = int(round(timestamp)) + 1
```

### Window Calculation

For each scene change frame, caption surrounding frames:

```python
for frame_num in scene_change_frames:
    for offset in range(-window_size, window_size + 1):
        caption_frame = frame_num + offset
        if caption_frame > 0:  # Frames start at 1
            frames_to_caption.add(caption_frame)
```

## Future Enhancements

Potential improvements:
- [ ] Adaptive window size based on scene duration
- [ ] Shot boundary detection as alternative to scene detection
- [ ] Hierarchical captioning (scene-level + detail-level)
- [ ] Motion-based importance scoring
- [ ] Audio-based scene change detection

## FAQ

**Q: Why not just caption every Nth frame?**
A: Fixed intervals miss semantic boundaries. Scene changes are more meaningful anchors.

**Q: What if a scene change is misdetected?**
A: The window approach is robust - even if detection is off by a frame or two, the window still captures the transition.

**Q: Can I caption all frames instead?**
A: Yes - set `frames_to_caption=None` in `caption_frame_with_os()`.

**Q: How do I know if window size is right?**
A: Check caption coverage - frames before/after should show clear progression. Increase if context is missing.

**Q: Does this affect VLM queries?**
A: No - all frames are still extracted and available. Only captioning is selective.

## References

- ffmpeg scene detection: https://ffmpeg.org/ffmpeg-filters.html#select_002c-aselect
- Shot transition detection: https://en.wikipedia.org/wiki/Shot_transition_detection
- VideoMME dataset: https://huggingface.co/datasets/lmms-lab/Video-MME
