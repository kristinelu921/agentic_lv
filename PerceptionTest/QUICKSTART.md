# Perception Test Pipeline - Quick Start Guide

Get up and running in 5 minutes.

## Step 1: Install Dependencies (2 minutes)

```bash
# Install system dependencies
sudo apt-get update && sudo apt-get install -y ffmpeg

# Install Python packages
pip install -r requirements.txt
```

## Step 2: Setup API Keys (1 minute)

Create `env.json`:

```bash
cat > env.json << EOF
{
  "openai_key": "sk-YOUR-KEY-HERE",
  "together_key": "YOUR-KEY-HERE"
}
EOF
```

Get keys:
- OpenAI: https://platform.openai.com/api-keys
- Together: https://api.together.xyz/settings/api-keys

## Step 3: Get Videos (depends on download speed)

### Option A: Official Source

```bash
# Follow instructions at:
https://github.com/deepmind/perception_test

# Create videos directory
mkdir -p perceptiontest_videos

# Place downloaded videos here:
# perceptiontest_videos/video_6358.mp4
# perceptiontest_videos/video_6359.mp4
# etc.
```

### Option B: HuggingFace (if you have access)

If Perception Test videos are available through HuggingFace with your credentials, you may be able to download them directly. Check the dataset page for details.

## Step 4: Quick Test (5-10 minutes)

```bash
# Test on 2 videos, 2 questions each
python test_perceptiontest_quick.py
```

Expected output:
```
Loading Perception Test dataset...
Processing Video 1/2: video_6358
  Extracting frames...
  Detecting scene changes...
  Generating captions...
  Processing questions...

OS Model Accuracy: 2/4 (50.00%)
```

## Step 5: Full Evaluation (several hours)

```bash
# Run on 10 videos from validation split
python run_perceptiontest.py \
  --config mc_question_val \
  --max_videos 10

# Or run on all validation videos (takes ~30+ hours)
python run_perceptiontest.py --config mc_question_val
```

## Troubleshooting

### Videos not found?
- Make sure videos are in `./perceptiontest_videos/`
- Filename format: `video_XXXX.mp4` or `video_XXXX.avi`

### FFmpeg error?
```bash
sudo apt-get install ffmpeg  # Linux
brew install ffmpeg          # macOS
```

### API key error?
- Verify `env.json` exists in current directory
- Check keys are valid and have credits

### Out of memory?
- Process fewer videos: `--max_videos 5`
- Use smaller concurrent batch size (edit script)

## Next Steps

See [README.md](README.md) for:
- Full documentation
- Command-line options
- Output structure
- Advanced usage

## Quick Reference

```bash
# Test setup
python test_perceptiontest_quick.py

# Run evaluation (validation split)
python run_perceptiontest.py --config mc_question_val --max_videos 10

# Run without critic (faster)
python run_perceptiontest.py --config mc_question_val --no_critic --max_videos 10

# Use custom video location
python run_perceptiontest.py --videos_dir /path/to/videos --max_videos 5

# Check results
cat perceptiontest_results/perceptiontest_summary.json
```

## Need Help?

1. Check [README.md](README.md) for detailed documentation
2. Review [Troubleshooting section](README.md#troubleshooting)
3. Check Perception Test official repo: https://github.com/deepmind/perception_test

---

**Ready?** Run `python test_perceptiontest_quick.py` to get started!
