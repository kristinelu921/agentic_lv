# VideoMME Evaluation Pipeline

This folder contains all the scripts needed to run the long-context video understanding pipeline on the VideoMME benchmark.

## Overview

VideoMME is a comprehensive benchmark for evaluating multi-modal models on long-form video understanding tasks. This pipeline adapts the ReACT-based video QA system (with optional critic module) to work with the VideoMME dataset from HuggingFace.

## Key Feature: Selective Frame Captioning

The pipeline uses an intelligent captioning strategy that balances efficiency with completeness:

1. **Extracts ALL frames at 1 FPS** - Every frame is available for VLM queries
2. **Detects scene changes** - Uses ffmpeg or visual embeddings to find major transitions
3. **Captions only frames around scene changes** - Default: 3 frames before + 3 after each change

**Benefits:**
- **70-90% cost reduction** - Caption only important transitions, not every frame
- **Complete frame coverage** - All frames still available for VLM queries during reasoning
- **Semantic alignment** - Focuses on meaningful visual changes
- **Configurable** - Adjust window size and detection sensitivity

**Scene Detection Methods:**
- **ffmpeg (default)**: Fast pixel-based detection, good for hard cuts
- **Visual embeddings (CLIP)**: Semantic understanding, better for conceptual scene changes

**Documentation:**
- [SCENE_CHANGES.md](SCENE_CHANGES.md) - Main approach (ffmpeg-based)
- [VISUAL_SCENE_DETECTION.md](VISUAL_SCENE_DETECTION.md) - Alternative approach (embedding-based)

## Files

### Main Scripts
- **run_videomme.py** - Main evaluation script that runs the full pipeline on VideoMME
- **test_videomme_quick.py** - Quick test script (1 video, 2 questions) to verify setup

### Pipeline Components
- **os_model.py** - Original Solution model (main reasoning agent with tool calling)
- **os_model_tools.py** - Tool implementations for OS model
- **critic_model_os.py** - Critic model that assesses OS model outputs
- **critic_response.py** - Re-evaluation module triggered by low critic confidence

### Video Processing
- **caption_frames_os.py** - Frame captioning using VLM
- **embed_frame_captions.py** - Embedding generation for semantic search
- **search_frame_captions.py** - Semantic caption search using embeddings

### Utilities
- **model_example_query.py** - Model query interface (LLM/VLM via Together API)
- **prompts.py** - All system prompts for the pipeline

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

Key dependencies:
- `datasets` - HuggingFace datasets library
- `yt-dlp` - YouTube video downloader
- `together` - Together API client
- `openai` - OpenAI API for embeddings
- `torch` - PyTorch (for some models)

### 2. Install ffmpeg

```bash
# Ubuntu/Debian
sudo apt-get update && sudo apt-get install -y ffmpeg

# macOS
brew install ffmpeg
```

### 3. Create API Keys File

Create `env.json` in this directory with your API keys:

```json
{
  "openai_key": "sk-...",
  "together_key": "..."
}
```

**IMPORTANT:** Never commit `env.json` - it contains sensitive API keys!

## Usage

### Quick Test (Recommended First)

Run a quick test with 1 video and 2 questions to verify everything works:

```bash
python test_videomme_quick.py
```

Expected time: ~20-30 minutes
Output: `./videomme_test_quick/`

### Full Evaluation

Run the full VideoMME evaluation:

```bash
# Basic usage (all videos, all questions)
python run_videomme.py --output_dir ./videomme_results

# Limit number of videos
python run_videomme.py --output_dir ./results --max_videos 10

# Limit questions per video
python run_videomme.py --output_dir ./results --max_questions_per_video 5

# Without critic module (faster, lower accuracy)
python run_videomme.py --output_dir ./results --no_critic

# Reprocess already-processed videos
python run_videomme.py --output_dir ./results --reprocess
```

### Command-Line Arguments

- `--subset` - Dataset subset to use (default: validation)
- `--output_dir` - Directory to store results (default: ./videomme_results)
- `--llm_model` - LLM model name (default: deepseek-ai/DeepSeek-V3.1)
- `--vlm_model` - VLM model name (default: meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8)
- `--max_videos` - Maximum number of videos to process (default: all)
- `--max_questions_per_video` - Maximum questions per video (default: all)
- `--no_critic` - Disable critic module (only use OS model)
- `--reprocess` - Reprocess videos even if already processed

## Pipeline Stages

### 1. Video Preprocessing (Automatic)

For each video, the pipeline automatically:
1. Downloads video from YouTube using yt-dlp
2. Extracts frames at 1 FPS using ffmpeg
3. Generates frame captions using VLM
4. Creates Character/Event/Scene (CES) logs
5. Generates global video summary
6. Embeds captions for semantic search

### 2. Question Answering (Per Question)

#### Stage 1: OS Model (Original Solution)
- Iterative reasoning agent with tool calling
- Tools: semantic caption search, VLM frame queries
- Maintains scratchpad for memory across iterations
- Outputs: answer, reasoning, evidence frames

#### Stage 2: Critic Model (Optional)
- Independently assesses OS model output
- Verifies evidence frames match reasoning
- Returns confidence score (0-100) and feedback

#### Stage 3: Re-evaluation (If needed)
- Triggered when critic confidence < 70%
- Uses critic feedback to refine search and reasoning
- Re-runs OS model with enhanced prompt

## Output Format

### Results File: `videomme_results.json`

```json
[
  {
    "video_id": "v1",
    "question_id": "q1",
    "question": "What color is the car?",
    "options": ["Red", "Blue", "Green", "Yellow"],
    "ground_truth": "A",
    "os_prediction": "A",
    "os_reasoning": "...",
    "os_frames": [123, 456, 789],
    "correct": true,
    "critic_confidence": 85,
    "critic_feedback": "...",
    "final_prediction": "A",
    "final_correct": true
  },
  ...
]
```

### Summary File: `videomme_summary.json`

```json
{
  "dataset_subset": "validation",
  "total_questions": 100,
  "os_correct": 60,
  "os_accuracy": 60.0,
  "final_correct": 65,
  "final_accuracy": 65.0,
  "llm_model": "deepseek-ai/DeepSeek-V3.1",
  "vlm_model": "meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8",
  "use_critic": true
}
```

### Video Directory Structure

```
output_dir/
└── <video_id>/
    ├── <video_id>.json                    # Video metadata
    ├── <video_id>.mp4                     # Downloaded video
    ├── <video_id>_answers.json            # OS model answers
    ├── <video_id>_critic_assessment.json  # Critic evaluations
    ├── frames/
    │   ├── frame_0001.jpg                 # Extracted at 1 FPS
    │   ├── frame_0002.jpg
    │   └── ...
    └── captions/
        ├── frame_captions.json            # Raw captions
        ├── frame_captions_sorted.json     # Sorted by timestamp
        ├── frame_captions_sorted_embeddings.jsonl  # Embedded
        ├── CES_logs.txt                   # Character/Event/Scene logs
        └── global_summary.txt             # Video summary
```

## Performance Tips

1. **Start with a Quick Test**: Run `test_videomme_quick.py` first to ensure setup is correct
2. **Use --max_videos**: Limit videos during development/testing
3. **Skip Existing**: By default, already-processed videos are skipped (use --reprocess to override)
4. **Disable Critic**: Use `--no_critic` for faster evaluation (reduces accuracy by ~5%)
5. **Monitor Output**: The script saves intermediate results after each question
6. **Check API Limits**: Ensure your Together/OpenAI API keys have sufficient credits

## Troubleshooting

### "yt-dlp not found"
Install yt-dlp: `pip install yt-dlp`

### "ffmpeg not found"
Install ffmpeg: `sudo apt-get install ffmpeg` (Ubuntu) or `brew install ffmpeg` (macOS)

### "Failed to download video"
- Check internet connection
- Verify YouTube video is accessible
- Some videos may be region-locked or deleted

### "datasets library not found"
Install datasets: `pip install datasets`

### API Rate Limits
- Reduce concurrent requests in the code
- Add delays between API calls
- Check API dashboard for usage limits

## Expected Performance

Based on research results:
- **OS Model Only**: ~60% accuracy
- **OS Model + Critic**: ~65% accuracy (+5% improvement)
- **Processing Time**: ~20-30 minutes per video (including preprocessing)
- **API Costs**: Varies by model and video length

## Model Configuration

Default models (configurable via CLI args):
- **LLM**: `deepseek-ai/DeepSeek-V3.1` (reasoning tasks)
- **VLM**: `meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8` (vision tasks)
- **Embeddings**: OpenAI `text-embedding-3-small` (semantic search)

All LLM/VLM queries go through Together API. Embeddings use OpenAI API.

## Citation

If you use this pipeline, please cite the original paper:

```
[Add citation details here]
```

## Related Work

- **LV-Bench**: Original benchmark this pipeline was designed for
- **VideoMME**: Current benchmark implementation
- **ReACT**: Reasoning + Acting framework used by OS model
- **Critic Module**: Novel assessment and re-evaluation approach

## License

[Add license information]

## Contact

[Add contact information]
