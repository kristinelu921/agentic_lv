# HourVideo Testing Pipeline

This directory contains scripts for testing the demo pipeline on videos from the HourVideo dataset.

## Quick Start

### Step 1: Select Test Videos and Questions

```bash
# Select 10 random videos from the samples split
python test_pipeline.py --split samples --n_videos 10 --output test_config.json

# Or use the dev split for more variety
python test_pipeline.py --split dev --n_videos 10
```

This generates a `test_config.json` file containing:
- Selected video UIDs
- Questions for each video
- Correct answers (if available in the split)
- Video metadata (duration, source, etc.)

**Available splits:**
- `samples` - 2 videos, 66 questions (has correct answers)
- `dev` - 50 videos, 1157 questions
- `test` - 500 videos, 12775 questions

### Step 2: Obtain Video Files

**Important:** The HourVideo dataset contains only metadata and questions, not the actual video files.

You have two options:

#### Option A: Download HourVideo Videos (Recommended for real testing)

The videos are from the KAUST Egocentric Action dataset. You'll need to:
1. Request access to the dataset from the HourVideo/KAUST source
2. Download the specific videos listed in your `test_config.json`
3. Place them in a directory structure like:

```
videos/
├── 6fd90f8d-7a4d-425d-a812-3268db0b0342/
│   └── video.mp4
└── c5851c24-4ae3-4430-b867-f43800f0f56e/
    └── video.mp4
```

#### Option B: Use Existing Videos for Quick Testing

For quick testing without downloading HourVideo videos, you can use videos from `../../scripts/videos/`:

```bash
# Create symbolic links to existing videos (for testing only)
mkdir -p test_videos
ln -s /resource/scripts/videos/00000028 test_videos/6fd90f8d-7a4d-425d-a812-3268db0b0342
ln -s /resource/scripts/videos/00000031 test_videos/c5851c24-4ae3-4430-b867-f43800f0f56e
```

Note: This is just for testing the pipeline - the questions may not match the video content!

### Step 3: Run the Batch Test

```bash
# Run with HourVideo videos
python run_batch_test.py \
    --config test_config.json \
    --videos_dir videos/ \
    --env_folder ../../scripts \
    --results_dir results/

# Or run with test videos (quick test)
python run_batch_test.py \
    --config test_config.json \
    --videos_dir test_videos/ \
    --env_folder ../../scripts \
    --results_dir results/
```

The script will:
1. Extract frames from each video (if not already done)
2. Generate captions using VLM
3. Embed captions for semantic search
4. Generate CES logs and global summary
5. Answer all questions for each video
6. Calculate accuracy (if correct answers available)
7. Save results to JSON files

### Step 4: View Results

Results are saved in the `results/` directory:

```
results/
├── <video_uid>_results.json     # Detailed results per video
├── <video_uid>_results.json
└── summary_YYYYMMDD_HHMMSS.json # Overall summary with accuracy
```

Each video result contains:
- Question text
- Model's answer
- Reasoning
- Evidence frames used
- Correct answer (if available)
- Whether the answer was correct

## Dataset Information

The HourVideo dataset contains:
- **Source:** KAUST Egocentric Action Dataset
- **Videos:** ~500 hour-long egocentric videos
- **Tasks:** Action recognition, temporal reasoning, scene understanding
- **Questions:** Multiple choice with text answers

### Example Question

```
Q: Identify the actions taken by the camera wearer that involved the use of technology.

A) The camera wearer engaged with technology by using a mobile phone,
   adjusting a cooker, and operating a smart home system.
B) The camera wearer engaged with technology by using a mobile phone
   and watching television.
C) ...

Correct: A
```

## Configuration

### Environment Setup

Make sure you have `env.json` in the `scripts/` directory:

```json
{
  "openai_key": "sk-...",
  "together_key": "..."
}
```

### Script Options

**test_pipeline.py:**
- `--split`: Dataset split (`samples`, `dev`, `test`)
- `--n_videos`: Number of videos to select
- `--seed`: Random seed for reproducibility
- `--output`: Output configuration file

**run_batch_test.py:**
- `--config`: Test configuration JSON file
- `--videos_dir`: Directory containing video subdirectories
- `--env_folder`: Folder with env.json
- `--results_dir`: Directory to save results

## Troubleshooting

**"Video directory not found"**
- Make sure video directories match the video_uid from the config
- Each video should be in its own subdirectory

**"ffmpeg not found"**
- Install: `sudo apt-get install ffmpeg`
- Or: `pip install opencv-python` (fallback)

**API rate limits**
- The script uses async processing but may hit rate limits on large batches
- Use smaller batches or add delays if needed

**Out of memory**
- Hour-long videos generate many frames (~1800 at 1 FPS)
- Consider reducing frame extraction rate in run_batch_test.py

## Files

- `get_dataset.py` - Downloads HourVideo metadata from HuggingFace
- `load_dataset.py` - Loads dataset from local parquet files
- `test_pipeline.py` - Selects random videos and generates test config
- `run_batch_test.py` - Runs the demo pipeline on multiple videos
- `data/` - Cached HourVideo dataset files (parquet)
- `results/` - Test results (created when you run tests)

## Example Workflow

```bash
# 1. Download dataset (already done if you ran get_dataset.py)
python get_dataset.py

# 2. Select 5 videos from samples split
python test_pipeline.py --split samples --n_videos 2 --output my_test.json

# 3. Prepare videos (download or symlink for testing)
mkdir -p test_videos
# ... place or link videos ...

# 4. Run tests
python run_batch_test.py --config my_test.json --videos_dir test_videos/

# 5. Check results
cat results/summary_*.json
```

## Notes

- Text-based questions only (excludes image-based navigation tasks)
- Processing one hour-long video takes ~10-30 minutes depending on:
  - Frame extraction speed
  - Caption generation speed (VLM API)
  - Number of questions
- Results include accuracy calculation if correct answers are available
- Each video is processed independently (can resume if interrupted)
