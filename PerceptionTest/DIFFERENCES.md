# Differences: VideoMME vs Perception Test

This document highlights the key differences between the VideoMME and Perception Test implementations.

## Dataset Differences

| Aspect | VideoMME | Perception Test |
|--------|----------|-----------------|
| **HuggingFace Dataset** | `lmms-lab/Video-MME` | `lmms-lab/PerceptionTest` |
| **Configuration** | Single split | `mc_question_val` (validation) or `mc_question` (test) |
| **Video Source** | YouTube (automatic download) | External download required |
| **Video ID Field** | `video_id` | `video_name` |
| **YouTube Field** | `videoID` | N/A (not from YouTube) |
| **Answer Options** | 4 choices (A, B, C, D) | 3 choices (A, B, C) |
| **Answer Format** | `answer` (letter) | `answer_id` (0, 1, 2) |
| **Question ID** | `question_id` (unique) | `question_id` (type) + generated unique ID |
| **Metadata Fields** | `duration`, `domain`, `sub_category` | `area`, `reasoning`, `tag` |

## Code Adaptations

### 1. Dataset Loading

**VideoMME:**
```python
ds = load_dataset("lmms-lab/Video-MME", split=dataset_subset)
video_id = example["video_id"]
youtube_id = example["videoID"]
```

**Perception Test:**
```python
ds = load_dataset("lmms-lab/PerceptionTest", dataset_config, split="test")
video_name = example["video_name"]
# No YouTube ID - videos downloaded separately
```

### 2. Video Acquisition

**VideoMME:**
```python
def download_youtube_video(video_id: str, output_path: str) -> bool:
    url = f"https://www.youtube.com/watch?v={video_id}"
    subprocess.run(["yt-dlp", "-o", output_path, url])
```

**Perception Test:**
```python
# No download function - videos must be pre-downloaded
video_file_path = os.path.join(videos_dir, f"{video_name}.mp4")
if not os.path.exists(video_file_path):
    print("Please download from: https://github.com/deepmind/perception_test")
```

### 3. Question Formatting

**VideoMME (4 options):**
```python
def format_videomme_question(question: str, options: List[str]) -> str:
    formatted = f"{question}\n\nOptions:\n"
    for i, option in enumerate(options):
        letter = chr(65 + i)  # A, B, C, D
        formatted += f"{letter}. {option}\n"
    formatted += "\nAnswer with a single letter (A, B, C, or D)."
    return formatted
```

**Perception Test (3 options):**
```python
def format_perceptiontest_question(question: str, options: List[str]) -> str:
    formatted = f"{question}\n\nOptions:\n"
    for i, option in enumerate(options):
        letter = chr(65 + i)  # A, B, C
        formatted += f"{letter}. {option}\n"
    formatted += "\nAnswer with a single letter (A, B, or C)."
    return formatted
```

### 4. Answer Mapping

**VideoMME:**
```python
# Direct letter comparison
ground_truth = example["answer"]  # "A", "B", "C", or "D"
os_prediction = answer.get("answer", "").strip().upper()
correct = os_prediction == ground_truth.upper()
```

**Perception Test:**
```python
# Convert between letter and ID
ground_truth = example.get("answer_id", None)  # 0, 1, or 2
answer_letter = answer.get("answer", "").strip().upper()
predicted_id = ord(answer_letter) - 65 if answer_letter in ['A', 'B', 'C'] else None
correct = predicted_id == int(ground_truth) if predicted_id is not None else False
```

### 5. Question ID Generation

**VideoMME:**
```python
question_id = example["question_id"]  # Already unique
```

**Perception Test:**
```python
# Generate unique ID from video name + question type
question_type = example["question_id"]  # Not unique (just type)
question_id = f"{video_name}_q{question_type}"  # Make unique
```

### 6. Result Structure

**VideoMME:**
```json
{
  "video_id": "001",
  "question_id": "001-1",
  "ground_truth": "C",
  "os_prediction": "A",
  "correct": false
}
```

**Perception Test:**
```json
{
  "video_name": "video_6358",
  "question_id": "video_6358_q1",
  "question_type": 1,
  "ground_truth_id": 1,
  "ground_truth_letter": "B",
  "os_prediction_id": 1,
  "os_prediction_letter": "B",
  "correct": true,
  "area": "memory",
  "tags": ["state_change"]
}
```

## Pipeline Similarities

The following components remain **identical** between implementations:

1. **Frame Extraction**: 1 FPS using ffmpeg
2. **Scene Detection**: Same threshold (0.4) and algorithm
3. **Captioning**: Same VLM and window strategy
4. **Embedding**: Same OpenAI embedding model
5. **OS Model**: Identical reasoning pipeline
6. **Critic**: Same assessment logic
7. **Tools**: Caption search and VLM query unchanged

## Usage Comparison

### VideoMME

```bash
# Simple - videos download automatically
python run_videomme.py \
  --subset validation \
  --max_videos 10
```

### Perception Test

```bash
# Requires manual video download first
# 1. Download videos to ./perceptiontest_videos/
# 2. Then run:
python run_perceptiontest.py \
  --config mc_question_val \
  --videos_dir ./perceptiontest_videos \
  --max_videos 10
```

## Performance Considerations

| Aspect | VideoMME | Perception Test |
|--------|----------|-----------------|
| **Video Length** | Variable (some very long) | ~23s average (shorter) |
| **Download Time** | Significant (YouTube) | One-time bulk download |
| **Total Videos** | ~900 videos | ~11.6k videos |
| **Questions** | ~2-5 per video | ~2-3 per video |
| **Processing Speed** | Slower (longer videos) | Faster (shorter videos) |

## When to Use Each

**Use VideoMME when:**
- Testing on long-form videos (minutes to hours)
- Easy automatic setup (YouTube download)
- Smaller dataset for quick experiments

**Use Perception Test when:**
- Testing on short-form videos (~20s)
- Diverse diagnostic evaluation
- Larger dataset for robust benchmarking
- Need fine-grained question categories

## Migration Guide

To convert VideoMME code to Perception Test:

1. **Change dataset loader**:
   ```python
   # Before
   ds = load_dataset("lmms-lab/Video-MME", split="validation")

   # After
   ds = load_dataset("lmms-lab/PerceptionTest", "mc_question_val", split="test")
   ```

2. **Remove YouTube download**:
   - Delete `download_youtube_video()` function
   - Require pre-downloaded videos instead

3. **Update field names**:
   - `video_id` → `video_name`
   - `videoID` → (not used)
   - `answer` → `answer_id`

4. **Adjust for 3 options**:
   - Change range from 4 to 3
   - Update validation: `['A', 'B', 'C', 'D']` → `['A', 'B', 'C']`

5. **Add ID/letter conversion**:
   ```python
   predicted_id = ord(answer_letter) - 65  # A=0, B=1, C=2
   ```

6. **Update result structure**:
   - Add both letter and ID fields
   - Include `area` and `tag` metadata

## Summary

The Perception Test adaptation maintains **100% of the core pipeline logic** while adapting only the **data loading and formatting** layers. This ensures consistency across benchmarks while supporting dataset-specific requirements.

---

For more details, see:
- [VideoMME README](../videomme/README.md)
- [Perception Test README](README.md)
