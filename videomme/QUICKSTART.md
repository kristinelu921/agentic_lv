# VideoMME Quick Start Guide

Get started with VideoMME evaluation in 5 minutes!

## Prerequisites

- Python 3.8+
- Internet connection (for downloading videos and API access)
- API keys for Together AI and OpenAI

## Step-by-Step Setup

### 1. Install Dependencies

```bash
cd videomme
pip install -r requirements.txt
```

### 2. Install ffmpeg

**Ubuntu/Debian:**
```bash
sudo apt-get update && sudo apt-get install -y ffmpeg
```

**macOS:**
```bash
brew install ffmpeg
```

**Windows:**
Download from https://ffmpeg.org/download.html

### 3. Set Up API Keys

Create `env.json` in this directory:

```bash
cp env.json.template env.json
```

Edit `env.json` and add your API keys:
- Get Together API key: https://api.together.xyz/
- Get OpenAI API key: https://platform.openai.com/api-keys

### 4. Run Quick Test

```bash
python test_videomme_quick.py
```

This will:
- Download 1 video from YouTube
- Extract frames at 1 FPS
- Generate captions and embeddings
- Answer 2 questions using the full pipeline
- Expected time: ~20-30 minutes

### 5. Check Results

```bash
ls videomme_test_quick/
cat videomme_test_quick/videomme_summary.json
```

## Next Steps

### Run on More Videos

```bash
# Process 5 videos
python run_videomme.py --max_videos 5 --output_dir ./results_5videos

# Process 10 videos with 3 questions each
python run_videomme.py --max_videos 10 --max_questions_per_video 3 --output_dir ./results
```

### Run Without Critic (Faster)

```bash
python run_videomme.py --max_videos 5 --no_critic --output_dir ./results_no_critic
```

### Full Evaluation

```bash
# Run on entire validation set (will take many hours!)
python run_videomme.py --subset validation --output_dir ./full_results
```

## Understanding the Output

### Directory Structure

After running, you'll see:

```
output_dir/
├── videomme_results.json      # Detailed results for each question
├── videomme_summary.json      # Summary statistics
└── <video_id>/               # One folder per video
    ├── <video_id>.mp4        # Downloaded video
    ├── frames/               # Extracted frames (1 per second)
    ├── captions/             # Captions, embeddings, logs
    └── <video_id>_answers.json  # Model predictions
```

### Results Format

**videomme_summary.json:**
```json
{
  "total_questions": 10,
  "os_accuracy": 60.0,        // OS model accuracy
  "final_accuracy": 65.0      // Final accuracy (with critic)
}
```

**videomme_results.json:**
```json
[
  {
    "video_id": "...",
    "question": "...",
    "ground_truth": "A",
    "os_prediction": "A",
    "final_prediction": "A",
    "correct": true
  }
]
```

## Common Issues

### "yt-dlp not found"
```bash
pip install yt-dlp
```

### "ffmpeg not found"
Install ffmpeg (see step 2 above)

### "API key error"
- Check that `env.json` exists in this directory
- Verify API keys are correct
- Check API credit balance

### "Download failed"
- Some YouTube videos may be unavailable/deleted
- Try another video or check your internet connection

### "Out of memory"
- Reduce `max_concurrent` in the code
- Process fewer videos at once

## Performance

- **Quick test (1 video, 2 questions)**: ~20-30 minutes
- **Per video processing**: ~15-20 minutes
- **Per question**: ~5-10 minutes
- **Full validation set**: Several hours to days (depending on dataset size)

## Tips

1. **Always start with quick test** to verify setup
2. **Use --max_videos during development** to limit costs
3. **Results are saved incrementally** - safe to interrupt and resume
4. **Already-processed videos are skipped** by default
5. **Monitor API usage** to avoid unexpected charges

## Getting Help

If you encounter issues:
1. Check the error message carefully
2. Verify all dependencies are installed
3. Ensure API keys are valid and have credits
4. Review the full README.md for detailed documentation

## Example Session

```bash
# 1. Setup
cd videomme
pip install -r requirements.txt
cp env.json.template env.json
# (edit env.json with your keys)

# 2. Quick test
python test_videomme_quick.py

# 3. Check results
cat videomme_test_quick/videomme_summary.json

# 4. Run on more videos
python run_videomme.py --max_videos 10 --output_dir ./my_results

# 5. View results
cat my_results/videomme_summary.json
```

## What's Happening Under the Hood?

1. **Video Download**: yt-dlp downloads video from YouTube
2. **Frame Extraction**: ffmpeg extracts 1 frame per second
3. **Captioning**: VLM generates descriptions for each frame
4. **Embedding**: OpenAI embeds captions for semantic search
5. **Logs**: System generates character/event/scene logs and summary
6. **OS Model**: Reasoning agent iteratively searches and answers
7. **Critic** (optional): Assesses answer quality and triggers re-eval if needed

That's it! You're ready to evaluate VideoMME.
