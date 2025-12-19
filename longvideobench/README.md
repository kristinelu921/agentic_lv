# LongVideoBench Pipeline

This directory contains the pipeline implementation for evaluating on the **LongVideoBench** dataset.

## Overview

LongVideoBench is a benchmark for long-context interleaved video-language understanding with:
- **6,678 human-annotated multiple-choice questions**
- **3,763 videos with subtitles** (8 seconds to 60 minutes long)
- **17 content categories** with referring reasoning tasks
- **Interleaved format**: Video frames + text subtitles

### Key Difference from LV-Bench

The main innovation in this pipeline is **subtitle integration**:
1. Frame captions are enriched with aligned subtitle text
2. Subtitles provide dialogue, narration, and audio cues
3. Semantic search operates over enriched captions (visual + textual)

This allows the model to leverage both visual content and spoken/written text.

## Directory Structure

```
longvideobench/
├── run_pipeline.py        # Main evaluation script
├── lvb_os_model.py        # LongVideoBench-specific OS model (uses enriched embeddings)
├── test_quick.py          # Quick test on 1 video, 2 questions
├── README.md              # This file
└── requirements.txt       # Additional dependencies (optional)
```

## Installation

### Prerequisites

1. **Install base dependencies** (from parent `scripts/` directory):
   ```bash
   pip install -r ../scripts/requirements.txt
   ```

2. **Install ffmpeg** (for frame extraction):
   ```bash
   sudo apt-get update && sudo apt-get install -y ffmpeg
   ```

3. **Create `env.json`** in the `scripts/` directory:
   ```json
   {
     "openai_key": "sk-...",
     "together_key": "..."
   }
   ```

### Download LongVideoBench Dataset

```bash
# Option 1: Using HuggingFace CLI
pip install huggingface_hub
huggingface-cli download longvideobench/LongVideoBench --repo-type dataset --local-dir ./lvb_dataset

# Option 2: Clone from GitHub
git clone https://github.com/longvideobench/LongVideoBench.git
cd LongVideoBench
# Follow their download instructions for videos and subtitles
```

Expected dataset structure:
```
lvb_dataset/
├── lvb_val.json              # Validation annotations
├── lvb_test_wo_gt.json       # Test annotations (no ground truth)
├── videos/
│   ├── video_001.mp4
│   ├── video_002.mp4
│   └── ...
└── subtitles/
    ├── video_001.srt
    ├── video_002.srt
    └── ...
```

## Usage

### Quick Test (1 video, 2 questions)

```bash
cd longvideobench
python test_quick.py
```

This will:
1. Prompt you for the dataset path
2. Process the first video with 2 questions
3. Show results and verify the pipeline works

### Full Evaluation

```bash
python run_pipeline.py \
  --dataset_path /path/to/lvb_dataset \
  --annotation_file lvb_val.json \
  --output_dir ./lvb_results \
  --max_videos 10
```

### Command-line Options

```bash
python run_pipeline.py --help
```

**Key arguments:**

| Argument | Description | Default |
|----------|-------------|---------|
| `--dataset_path` | Path to LongVideoBench dataset | **Required** |
| `--annotation_file` | Annotation file (lvb_val.json or lvb_test_wo_gt.json) | `lvb_val.json` |
| `--output_dir` | Output directory for results | `./lvb_results` |
| `--llm_model` | LLM model name | `deepseek-ai/DeepSeek-V3.1` |
| `--vlm_model` | VLM model name | `meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8` |
| `--max_videos` | Max videos to process (None = all) | `None` |
| `--no_critic` | Disable critic module | `False` |
| `--no_skip` | Don't skip already processed videos | `False` |

### Example: Evaluate first 5 videos

```bash
python run_pipeline.py \
  --dataset_path /data/longvideobench \
  --output_dir ./results \
  --max_videos 5 \
  --llm_model deepseek-ai/DeepSeek-V3.1 \
  --vlm_model meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8
```

## Pipeline Stages

### Stage 1: Video Preprocessing (Automatic)

For each video, the pipeline:
1. **Extracts frames** at 1 FPS using ffmpeg
2. **Generates captions** using VLM (Llama-4-Maverick)
3. **Parses subtitle file** (SRT format)
4. **Integrates subtitles** with frame captions at matching timestamps
5. **Creates CES logs** (Characters, Events, Scenes)
6. **Generates global summary**
7. **Embeds enriched captions** using OpenAI embeddings

**Output:** Each video gets a directory with:
```
output_dir/<video_id>/
├── frames/                                    # Extracted frames (1 FPS)
├── captions/
│   ├── frame_captions.json                    # Raw VLM captions
│   ├── frame_captions_sorted.json             # Chronological
│   ├── frame_captions_enriched.json           # With subtitles! ⭐
│   ├── frame_captions_enriched_embeddings.jsonl  # Embedded for search
│   ├── subtitle_summary.txt                   # Subtitle transcript
│   ├── CES_logs.txt                           # Character/Event/Scene logs
│   └── global_summary.txt                     # Video summary
└── <video_id>_answers.json                    # Question answers
```

### Stage 2: Question Answering (ReACT Loop)

The **OS Model** (`lvb_os_model.py`) uses a ReACT (Reasoning + Acting) framework:

1. **CAPTION_SEARCH**: Semantic search over enriched captions (visual + subtitles)
2. **VLM_QUERY**: Visual question-answering on selected frames
3. **FINAL_ANSWER**: Returns answer with evidence frames

**Key difference:** Caption search now includes subtitle text, enabling:
- Finding scenes by spoken dialogue
- Matching questions about audio/narration
- Temporal reasoning with both visual and textual cues

### Stage 3: Critic Module (Optional)

The **Critic** assesses answer confidence:
- Verifies evidence frames match reasoning
- Returns confidence score (0-100)
- If confidence < 70%, triggers re-evaluation with feedback

## Output Format

### Results File

`output_dir/longvideobench_results.json`:

```json
{
  "metrics": {
    "total_questions": 100,
    "total_with_ground_truth": 100,
    "os_correct": 58,
    "os_accuracy": 58.0,
    "final_correct": 65,
    "final_accuracy": 65.0,
    "improvement": 7.0,
    "category_metrics": {
      "movie": {"total": 30, "os_accuracy": 60.0, "final_accuracy": 66.7},
      "tv_show": {"total": 25, "os_accuracy": 56.0, "final_accuracy": 64.0}
    }
  },
  "results": [
    {
      "video_id": "video_001",
      "question_id": "q1",
      "question": "What does the character say before leaving?",
      "options": ["Goodbye", "See you", "Later", "Take care"],
      "category": "movie",
      "ground_truth": "B",
      "os_prediction": "B",
      "os_reasoning": "The subtitle at frame 145 shows 'See you' spoken by the character...",
      "os_frames": ["frames/frame_0145.jpg"],
      "correct": true,
      "critic_confidence": 92,
      "final_prediction": "B",
      "final_correct": true
    }
  ]
}
```

## Subtitle Integration Details

### SRT Parsing

The pipeline parses SRT subtitle files:

```srt
1
00:00:10,500 --> 00:00:13,000
Hello, how are you?

2
00:00:14,000 --> 00:00:16,500
I'm doing great, thanks!
```

### Caption Enrichment

For each frame at timestamp `T` seconds:
1. Find subtitles overlapping with `T` (±1 second window)
2. Append subtitle text to frame caption:

```json
{
  "frame_path": "frames/frame_0012.jpg",
  "caption": "A person smiling and talking [Subtitle: Hello, how are you?]",
  "has_subtitle": true,
  "subtitle_text": "Hello, how are you?"
}
```

### Semantic Search

When the model searches for "person asking how are you":
- Embedding captures both visual (person, smiling) and textual ("how are you")
- Returns frames where the dialogue matches

## Troubleshooting

### Issue: Missing subtitle files

**Symptom:** Warning: "Subtitle file not found"

**Solution:** The pipeline will continue without subtitles. To add them:
1. Download subtitle files from LongVideoBench
2. Place in `dataset_path/subtitles/` as `<video_id>.srt`

### Issue: ffmpeg not found

**Symptom:** "ERROR: ffmpeg not found"

**Solution:**
```bash
sudo apt-get update && sudo apt-get install -y ffmpeg
```

### Issue: OpenAI API key error

**Symptom:** "OpenAI API key not found"

**Solution:** Create `scripts/env.json`:
```json
{
  "openai_key": "sk-...",
  "together_key": "..."
}
```

### Issue: Out of memory during embedding

**Symptom:** Process killed during embedding step

**Solution:** Process videos in smaller batches:
```bash
python run_pipeline.py --max_videos 1  # Process one at a time
```

## Model Configuration

### Supported Models

You can use any Together AI hosted models:

**LLMs (Reasoning):**
- `deepseek-ai/DeepSeek-V3.1` (default, best performance)
- `meta-llama/Llama-3.3-70B-Instruct-Turbo`
- `Qwen/QwQ-32B-Preview`

**VLMs (Vision):**
- `meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8` (default)
- `meta-llama/Llama-3.2-11B-Vision-Instruct-Turbo`

**Embeddings:**
- `text-embedding-3-large` (OpenAI, used by default)
- `text-embedding-3-small` (OpenAI, faster)

### Cost Estimation

For 100 videos with average 5 questions each (500 total questions):

- **Frame extraction**: Free (local ffmpeg)
- **VLM captioning**: ~$5-10 (Together AI, depends on video length)
- **Embeddings**: ~$1-2 (OpenAI)
- **LLM queries**: ~$10-20 (Together AI, DeepSeek-V3 is cheap)
- **Total**: ~$15-35 for 500 questions

## Performance Expectations

Based on LV-Bench results (similar pipeline):
- **OS Model alone**: ~58-60% accuracy
- **OS + Critic**: ~63-65% accuracy (+5% improvement)

LongVideoBench may be more challenging due to:
- Longer videos (up to 60 minutes)
- Referring reasoning tasks
- Diverse content categories

## Citation

If you use this pipeline for LongVideoBench evaluation, please cite:

```bibtex
@inproceedings{longvideobench2024,
  title={LongVideoBench: A Benchmark for Long-context Interleaved Video-Language Understanding},
  author={},
  booktitle={NeurIPS 2024 Datasets and Benchmarks Track},
  year={2024}
}
```

## Support

For issues specific to:
- **LongVideoBench dataset**: See https://github.com/longvideobench/LongVideoBench
- **This pipeline**: Open an issue in the parent repository

## Advanced Usage

### Custom Prompts

To modify prompts, edit `scripts/prompts.py`:
- `initial_prompt()`: First reasoning step
- `followup_prompt()`: After each tool use
- `finish_prompt()`: Final answer synthesis

### Parallel Processing

To process multiple videos in parallel:
```bash
# Process videos 0-10 in one terminal
python run_pipeline.py --max_videos 10 --output_dir ./results_batch1 &

# Process videos 10-20 in another terminal
python run_pipeline.py --max_videos 10 --output_dir ./results_batch2 &
```

Note: Each process needs its own output directory.

### Debug Mode

To see detailed logs:
```bash
python run_pipeline.py --dataset_path /data/lvb --max_videos 1
# Logs saved to: ./lvb_results/logs/log_video_<video_id>_<question_id>/log.log
```

## License

This pipeline extends the original LV-Bench implementation for LongVideoBench.
LongVideoBench dataset: CC-BY-NC-SA 4.0 (non-commercial use only)
