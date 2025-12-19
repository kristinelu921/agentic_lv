# Perception Test Pipeline

Framework for running the long-context video understanding pipeline on the [Perception Test](https://github.com/deepmind/perception_test) dataset.

## Overview

This pipeline adapts the existing video understanding framework to work with Perception Test, a diagnostic benchmark for multimodal video models containing 11.6k real-world videos (~23s average length) with dense annotations.

### Key Features

- **Three-stage pipeline**: OS Model (reasoning) → Critic (assessment) → Re-evaluation (if needed)
- **Multi-granularity video representation**: Frame captions, CES logs, global summaries
- **Semantic search**: OpenAI embeddings + cosine similarity for frame retrieval
- **Scene-aware captioning**: Smart frame selection based on scene change detection

## Quick Start

### 1. Prerequisites

```bash
# Install system dependencies
sudo apt-get update
sudo apt-get install -y ffmpeg

# Or on macOS
brew install ffmpeg
```

### 2. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 3. Setup API Keys

Create `env.json` in this directory:

```json
{
  "openai_key": "sk-...",
  "together_key": "..."
}
```

Get API keys:
- OpenAI: https://platform.openai.com/api-keys (for embeddings)
- Together AI: https://api.together.xyz/settings/api-keys (for LLM/VLM)

### 4. Download Perception Test Videos

Videos must be downloaded separately from the official source.

**Option 1: Official Repository**
```bash
# Clone the Perception Test repository
git clone https://github.com/deepmind/perception_test.git

# Videos are available for download - follow instructions in the repo
# Place videos in ./perceptiontest_videos/ directory
```

**Option 2: HuggingFace (if available)**

Check if videos are available through HuggingFace datasets. If you have access tokens, you may be able to download directly.

**Expected Structure:**
```
./perceptiontest_videos/
├── video_6358.mp4
├── video_6359.mp4
├── video_6360.mp4
└── ...
```

### 5. Quick Test

Run a quick test on 2 videos to verify setup:

```bash
python test_perceptiontest_quick.py
```

This will:
- Load 2 videos from the validation split
- Process 2 questions per video
- Extract frames, generate captions, and answer questions
- Save results to `./test_output/`

Expected output:
```
Video 1/2: video_6358
Processing 2 questions for this video
...
OS Model Accuracy: 1/4 (25.00%)
```

## Full Evaluation

### Run on Validation Split

The validation split includes ground truth answers for evaluation:

```bash
# Run on first 10 videos
python run_perceptiontest.py \
  --config mc_question_val \
  --output_dir ./perceptiontest_results \
  --max_videos 10

# Run on all validation videos
python run_perceptiontest.py \
  --config mc_question_val \
  --output_dir ./perceptiontest_results
```

### Run on Test Split

The test split does not include ground truth (for official evaluation):

```bash
python run_perceptiontest.py \
  --config mc_question \
  --output_dir ./perceptiontest_test_results \
  --max_videos 50
```

### Command-Line Options

```bash
python run_perceptiontest.py --help
```

| Option | Default | Description |
|--------|---------|-------------|
| `--config` | `mc_question_val` | Dataset config: `mc_question_val` (validation) or `mc_question` (test) |
| `--output_dir` | `./perceptiontest_results` | Directory for processed data and results |
| `--videos_dir` | `./perceptiontest_videos` | Directory containing video files |
| `--llm_model` | `deepseek-ai/DeepSeek-V3.1` | LLM model for reasoning |
| `--vlm_model` | `meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8` | VLM model for vision |
| `--max_videos` | None (all) | Maximum number of videos to process |
| `--max_questions_per_video` | None (all) | Maximum questions per video |
| `--no_critic` | False | Disable critic module (OS model only) |
| `--reprocess` | False | Reprocess videos even if already done |

## Dataset Information

### Perception Test Structure

- **Source**: [lmms-lab/PerceptionTest](https://huggingface.co/datasets/lmms-lab/PerceptionTest) on HuggingFace
- **Total samples**: ~30,668 questions across 11.6k videos
- **Video length**: ~23 seconds average
- **Question format**: Multiple choice with 3 options (A, B, C)

### Dataset Configurations

1. **`mc_question_val` (Validation)**
   - Includes ground truth answers (`answer_id` field)
   - Use for evaluation and development
   - Fields: `video_name`, `question`, `options`, `answer_id`, `question_id`, `area`, `reasoning`, `tag`

2. **`mc_question` (Test)**
   - No ground truth answers (for challenge submission)
   - Fields: `video_name`, `question`, `options`, `question_id`

### Question Categories

Perception Test covers diverse video understanding tasks:
- **Memory**: Tracking state changes across time
- **Abstraction**: Understanding high-level concepts
- **Physics**: Reasoning about physical interactions
- **Semantics**: Object and action recognition

## Output Structure

### Processed Video Directory

```
output_dir/
└── video_6358/
    ├── video_6358.json                          # Video metadata
    ├── scene_changes.json                       # Detected scene changes
    ├── frames/
    │   ├── frame_0001.jpg                       # Extracted at 1 FPS
    │   ├── frame_0002.jpg
    │   └── ...
    └── captions/
        ├── frame_captions.json                  # Raw VLM captions
        ├── frame_captions_sorted.json           # Sorted by timestamp
        ├── frame_captions_sorted_embeddings.jsonl  # OpenAI embeddings
        ├── CES_logs.txt                         # Character/Event/Scene logs
        └── global_summary.txt                   # Video summary
```

### Results Files

**`perceptiontest_results.json`**
```json
[
  {
    "video_name": "video_6358",
    "question_id": "video_6358_q1",
    "question": "How many times did the person launch the object?",
    "options": ["Once", "Twice", "Three times"],
    "ground_truth_id": 1,
    "ground_truth_letter": "B",
    "os_prediction_letter": "B",
    "os_prediction_id": 1,
    "os_reasoning": "Based on VLM analysis of frames...",
    "os_frames": [5, 12, 18],
    "correct": true,
    "critic_confidence": 85,
    "final_prediction_letter": "B",
    "final_correct": true
  }
]
```

**`perceptiontest_summary.json`**
```json
{
  "dataset_config": "mc_question_val",
  "total_questions": 100,
  "questions_with_ground_truth": 100,
  "os_correct": 58,
  "os_accuracy": 58.0,
  "final_correct": 62,
  "final_accuracy": 62.0,
  "llm_model": "deepseek-ai/DeepSeek-V3.1",
  "vlm_model": "meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8",
  "use_critic": true
}
```

## Pipeline Architecture

### 1. Video Preprocessing

```
Video File → Extract Frames (1 FPS) → Detect Scene Changes → Caption Frames
                                                              ↓
                                           Generate CES Logs + Summary
                                                              ↓
                                           Embed Captions for Search
```

### 2. Question Answering (OS Model)

```
Question → OS Model (ReACT loop)
             ↓
          Tools:
          - Caption Search: Semantic search over frame captions
          - VLM Query: Visual analysis of specific frames
             ↓
          Answer + Reasoning + Evidence Frames
```

### 3. Quality Assessment (Critic)

```
Answer + Reasoning + Frames → Critic Model
                                ↓
                    Confidence Score + Feedback
                                ↓
                    If confidence < 70%:
                    Re-evaluate with enhanced prompt
```

## Model Configuration

### Default Models

- **LLM**: `deepseek-ai/DeepSeek-V3.1` (reasoning and tool use)
- **VLM**: `meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8` (image understanding)
- **Embeddings**: OpenAI `text-embedding-3-small` (semantic search)

### Customizing Models

```bash
# Use different models
python run_perceptiontest.py \
  --llm_model "meta-llama/Llama-3.1-70B-Instruct-Turbo" \
  --vlm_model "Qwen/Qwen2-VL-72B-Instruct" \
  --config mc_question_val
```

All models are accessed through Together AI API (except embeddings via OpenAI).

## Performance Expectations

### Processing Time

- **Per video**: ~15-20 minutes (including preprocessing)
- **Per question**: ~5-10 minutes (depends on complexity)
- **100 videos**: ~25-30 hours end-to-end

### Accuracy Baseline

Expected accuracy on Perception Test (based on similar benchmarks):
- OS Model only: ~55-60%
- With Critic: ~60-65% (+5% improvement)

Actual performance depends on:
- Video complexity and length
- Question difficulty
- Model quality (LLM/VLM selection)

## Troubleshooting

### Video Files Not Found

**Error**: `ERROR: Video file not found: ./perceptiontest_videos/video_6358.mp4`

**Solution**: Download videos from official source:
```bash
# Follow instructions at:
https://github.com/deepmind/perception_test
```

### FFmpeg Not Installed

**Error**: `ERROR: ffmpeg not found`

**Solution**:
```bash
# Ubuntu/Debian
sudo apt-get install ffmpeg

# macOS
brew install ffmpeg
```

### API Key Errors

**Error**: `openai.AuthenticationError: Incorrect API key`

**Solution**: Verify `env.json` exists and contains valid keys:
```json
{
  "openai_key": "sk-proj-...",
  "together_key": "..."
}
```

### Memory Issues

**Error**: CUDA out of memory or system RAM exhausted

**Solution**:
- Reduce `max_concurrent` in captioning (edit `run_perceptiontest.py` line 372)
- Process fewer videos at a time using `--max_videos`
- Use smaller models

### Import Errors

**Error**: `ModuleNotFoundError: No module named 'caption_frames_os'`

**Solution**: Ensure all pipeline scripts are in the PerceptionTest directory:
```bash
ls PerceptionTest/*.py
# Should show: caption_frames_os.py, os_model.py, critic_model_os.py, etc.
```

## Advanced Usage

### Running Without Critic

For faster processing (no quality assessment):

```bash
python run_perceptiontest.py \
  --config mc_question_val \
  --no_critic \
  --max_videos 20
```

### Reprocessing Videos

To regenerate captions/embeddings for already-processed videos:

```bash
python run_perceptiontest.py \
  --config mc_question_val \
  --reprocess \
  --max_videos 5
```

### Custom Video Directory

If videos are in a different location:

```bash
python run_perceptiontest.py \
  --config mc_question_val \
  --videos_dir /path/to/perception_test/videos \
  --output_dir ./my_results
```

## Files in This Directory

| File | Purpose |
|------|---------|
| `run_perceptiontest.py` | Main evaluation script |
| `test_perceptiontest_quick.py` | Quick test on 2 videos |
| `caption_frames_os.py` | Frame captioning with VLM |
| `os_model.py` | Reasoning agent (ReACT loop) |
| `critic_model_os.py` | Quality assessment module |
| `critic_response.py` | Re-evaluation module |
| `embed_frame_captions.py` | Caption embedding |
| `search_frame_captions.py` | Semantic caption search |
| `model_example_query.py` | Model API interface |
| `prompts.py` | System prompts |
| `os_model_tools.py` | Tool definitions for OS model |
| `requirements.txt` | Python dependencies |
| `env.json.template` | Template for API keys |

## Citation

If you use this pipeline for research, please cite:

**Perception Test:**
```bibtex
@article{patraucean2023perception,
  title={Perception Test: A Diagnostic Benchmark for Multimodal Video Models},
  author={Patraucean, Viorica and Smaira, Lucas and others},
  journal={arXiv preprint arXiv:2305.13786},
  year={2023}
}
```

**Original Pipeline:**
```bibtex
@article{your_paper,
  title={Long-Context Video Understanding with Agentic Pipeline},
  author={Your Name},
  year={2024}
}
```

## Support

For issues specific to:
- **Perception Test dataset**: https://github.com/deepmind/perception_test
- **Pipeline bugs**: Create an issue in this repository
- **API issues**: Check Together AI or OpenAI documentation

## License

This code is provided for research purposes. Video content from Perception Test is licensed under CC-BY (see official repository for details).

---

**Dataset**: [lmms-lab/PerceptionTest](https://huggingface.co/datasets/lmms-lab/PerceptionTest)
**Paper**: [Perception Test arXiv](https://arxiv.org/abs/2305.13786)
**Official Repo**: [GitHub](https://github.com/deepmind/perception_test)
