# Benchmark Pipelines

This repository now contains complete pipeline implementations for **four** video understanding benchmarks, each in its own self-contained folder.

## Overview

Each benchmark folder contains:
- All core pipeline components (copied locally)
- Benchmark-specific runner script
- Complete documentation (README.md)
- Requirements and environment template

## Available Benchmarks

### 1. VideoMME (`videomme/`)

**Focus:** Multi-domain video understanding with diverse question types

**Usage:**
```bash
cd videomme
python run_videomme.py --output_dir ./results --max_videos 10
```

**Key Features:**
- Automatically downloads videos from YouTube
- Supports validation/test splits from HuggingFace dataset
- Scene change detection for intelligent frame selection
- 4-choice multiple choice questions

**Dataset:** `lmms-lab/Video-MME` from HuggingFace

---

### 2. LongVideoBench (`LongVideoBench/`)

**Focus:** Long-form video understanding with temporal reasoning

**Usage:**
```bash
cd LongVideoBench
python run_longvideobench.py /path/to/dataset.json \
    --output_dir ./results \
    --max_videos 10
```

**Key Features:**
- Supports both YouTube URLs and local video files
- Optimized for long-duration videos
- Scene-based frame selection
- Flexible question format

**Dataset Format:**
```json
[
  {
    "video_id": "video_001",
    "video_url": "https://youtube.com/watch?v=...",
    "question": "What happens in the video?",
    "options": ["A", "B", "C", "D"],
    "answer": "A"
  }
]
```

---

### 3. EgoSchema (`EgoSchema/`)

**Focus:** Egocentric video understanding with long-term dependencies

**Usage:**
```bash
cd EgoSchema
python run_egoschema.py /path/to/questions.json /path/to/videos_dir \
    --output_dir ./results \
    --max_videos 10
```

**Key Features:**
- 5-choice multiple choice (A-E)
- Egocentric (first-person) perspective videos
- Questions about activity intent and planning
- Very long videos (3+ minutes)

**Dataset Format:**
```json
[
  {
    "q_uid": "00000000-0000-0000-0000-000000000001",
    "question": "What is the overall goal?",
    "option 0": "Preparing a meal",
    "option 1": "Cleaning kitchen",
    "option 2": "Organizing groceries",
    "option 3": "Repairing appliances",
    "option 4": "Decorating space",
    "answer": 0,
    "video_filename": "video_001.mp4"
  }
]
```

---

### 4. CinePile (`CinePile/`)

**Focus:** Cinematic long-form content (movies, TV shows)

**Usage:**
```bash
cd CinePile
python run_cinepile.py /path/to/questions.json /path/to/videos_dir \
    --output_dir ./results \
    --max_videos 10
```

**Key Features:**
- Optimized for very long videos (movies, episodes)
- Uses symlinks to save disk space
- Extended timeouts for processing
- Multiple questions per video supported
- Questions about plot, characters, themes, cinematography

**Dataset Format:**
```json
[
  {
    "video_id": "movie_001",
    "question_id": "q1",
    "question": "What is the main character's motivation?",
    "options": ["A", "B", "C", "D"],
    "answer": "A",
    "video_filename": "movie_001.mp4"
  }
]
```

---

## Common Features Across All Benchmarks

### Pipeline Components

Each benchmark includes these core components:

1. **os_model.py** - Main reasoning agent (ReACT framework)
2. **critic_model_os.py** - Independent assessment module
3. **critic_response.py** - Re-evaluation based on critic feedback
4. **caption_frames_os.py** - VLM-based frame captioning
5. **embed_frame_captions.py** - Semantic embedding of captions
6. **search_frame_captions.py** - Caption search with cosine similarity
7. **detect_scene_changes_visual.py** - Scene change detection
8. **prompts.py** - All system prompts
9. **model_example_query.py** - LLM/VLM query interface

### Common Setup

For all benchmarks:

1. **Install dependencies:**
   ```bash
   cd <benchmark_folder>
   pip install -r requirements.txt
   ```

2. **Install system tools:**
   ```bash
   sudo apt-get update && sudo apt-get install -y ffmpeg
   pip install yt-dlp  # For YouTube downloads (VideoMME, LongVideoBench)
   ```

3. **Configure API keys:**
   ```bash
   cp env.json.template env.json
   # Edit env.json with your keys
   ```

### Common Options

All benchmark runners support:

- `--output_dir` - Where to save results
- `--llm_model` - LLM for reasoning (default: DeepSeek-V3.1)
- `--vlm_model` - VLM for vision (default: Llama-4-Maverick)
- `--max_videos` - Limit number of videos to process
- `--no_critic` - Disable critic module (faster, lower accuracy)
- `--reprocess` - Force reprocessing of cached videos

### Output Structure

Each benchmark produces:

```
output_dir/
├── <benchmark>_results.json      # Detailed per-question results
├── <benchmark>_summary.json      # Accuracy statistics
└── <video_id>/                   # Per-video processing outputs
    ├── frames/                   # Extracted frames (1 FPS)
    ├── captions/                 # Captions, logs, embeddings
    ├── scene_changes.json        # Scene detection results
    └── <video_id>_answers.json   # Model predictions
```

## Pipeline Architecture

All benchmarks use the same three-stage architecture:

1. **OS Model (Original Solution)**
   - ReACT framework with iterative tool calling
   - Tools: semantic search, VLM frame queries
   - Outputs answer with reasoning and evidence frames

2. **Critic Model**
   - Independent assessment of OS output
   - Verifies evidence supports reasoning
   - Returns confidence score (0-100)

3. **Critic Response**
   - Re-evaluates if confidence < 70%
   - Uses critic feedback to improve answer
   - Final answer returned

## Performance Comparison

Based on VideoMME experiments:

| Configuration | Typical Accuracy |
|--------------|------------------|
| OS Model only | ~60% |
| OS + Critic | ~65% |
| Improvement | +5% |

## Choosing a Benchmark

| Benchmark | Video Length | Perspective | Domain | Questions/Video |
|-----------|-------------|-------------|---------|-----------------|
| VideoMME | Mixed | Third-person | Multi-domain | Multiple |
| LongVideoBench | Long (>5min) | Third-person | General | 1-3 |
| EgoSchema | Very long (>3min) | First-person | Activities | 1 |
| CinePile | Very long (>1hr) | Third-person | Cinematic | Multiple |

## Citation

If you use these pipelines, please cite the original work:

```bibtex
@article{longvideo2024,
  title={Long-Context Video Understanding with Agentic Pipeline},
  author={...},
  year={2024}
}
```

## Development

Each benchmark folder is self-contained. To modify:

1. Edit pipeline components within the benchmark folder
2. Test with a small subset using `--max_videos`
3. Changes won't affect other benchmarks

To add a new benchmark:

1. Copy one of the existing folders
2. Modify the `run_<benchmark>.py` script
3. Update README with benchmark-specific details
4. Add dataset format documentation

## Troubleshooting

**ImportError: No module named 'datasets'**
- For VideoMME: `pip install datasets`

**ffmpeg not found**
- Install: `sudo apt-get install ffmpeg`

**Out of memory**
- Reduce `max_concurrent` in caption_frames_os.py
- Process fewer videos at once

**Slow processing**
- Use `--no_critic` flag
- Increase scene change threshold (captions fewer frames)
- Use faster/smaller models

## License

Same as parent repository.
