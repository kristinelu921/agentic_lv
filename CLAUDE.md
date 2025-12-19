# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

This is a long-context video understanding research project that uses an agentic pipeline combining LLMs and VLMs to answer questions about multi-hour videos. The system uses a ReACT (Reasoning + Acting) framework with a novel critic module that assesses and prompts re-evaluation of answers. The approach achieves 65.18% accuracy on LV-Bench using only open-source models, with the critic module contributing a 5% accuracy improvement.

## Core Architecture

### Three-Stage Pipeline

1. **OS Model (Original Solution)** - `scripts/os_model.py`
   - Main reasoning agent that answers questions about videos
   - Uses iterative tool-calling with a scratchpad for memory
   - Tools: caption search (semantic embedding search) and VLM queries
   - Outputs: answer, reasoning, evidence frames

2. **Critic Model** - `scripts/critic_model_os.py`
   - Independent assessment of OS model outputs
   - Verifies evidence frames match reasoning
   - Returns confidence score and suggestions for improvement
   - Triggers re-evaluation if confidence < 70%

3. **Critic Response** - `scripts/critic_response.py`
   - Re-evaluates answers when critic confidence is low
   - Uses critic feedback to refine search and reasoning

### Video Representation (Three Granularities)

Videos are represented as searchable text at multiple levels:

1. **Frame-centric captions** (`C_f`) - 1 FPS frame captions stored in `captions/frame_captions.json`
2. **Character/Event/Scene logs** (`C_c`) - Recurring elements stored in `captions/CES_logs.txt`
3. **Global summary** (`C_g`) - High-level plot summary in `captions/global_summary.txt`

Frame captions are embedded using OpenAI's embedding model and stored in `captions/frame_captions_sorted_embeddings.jsonl` for semantic search.

### Key Components

- **`model_example_query.py`** - Query interface for LLMs and VLMs (Together API, async support)
- **`search_frame_captions.py`** - Semantic caption search using OpenAI embeddings and cosine similarity
- **`prompts.py`** - All system prompts including initial, followup, and response parsing
- **`embed_frame_captions.py`** - Embeds frame captions for semantic search
- **`caption_frames_os.py`** - Generates frame captions using VLM

## Development Commands

### Environment Setup

1. **Install dependencies:**
   ```bash
   pip install -r scripts/requirements.txt
   # or for demo:
   pip install -r demo/requirements.txt
   ```

2. **Create `env.json` in scripts/ or demo/ directory:**
   ```json
   {
     "openai_key": "sk-...",
     "together_key": "..."
   }
   ```
   Note: Never commit `env.json` - it contains API keys

3. **Install ffmpeg (recommended for frame extraction):**
   ```bash
   sudo apt-get update && sudo apt-get install -y ffmpeg
   # Fallback: pip install opencv-python
   ```

### Running the Pipeline

**Demo (single video, free-form question):**
```bash
# Full pipeline: extract frames → captions → embeddings → logs → answer
python demo/run_demo_one_video.py /abs/path/to/video_dir /abs/path/to/env_folder "Your question" --uid q1

# Q&A only (if frames/captions exist):
python demo/one_question_demo.py /abs/path/to/video_dir "Your question"
```

**Full pipeline (with critic, for evaluation):**
```bash
python scripts/one_question.py <vid_dir> <video_id> <uid> "question text"
# Example: python scripts/one_question.py scripts/videos 00000031 q1 "What color is the room?"
```

**Caption frames:**
```bash
cd scripts
python caption_frames_os.py --frames_dir /path/to/frames --output_file captions.json
```

**Embed captions:**
```bash
cd scripts
python embed_frame_captions.py /path/to/frame_captions_sorted.json /path/to/output.jsonl
```

## Data Structure

### Video Directory Structure
```
scripts/videos/<video_id>/
├── <video_id>.json                    # Video metadata (YouTube URL, status)
├── <video_id>_questions.json          # Questions for this video
├── <video_id>_answers.json            # OS model answers
├── <video_id>_critic_assessment.json  # Critic evaluations
├── <video_id>_re_evaluated.json       # Re-evaluated answers
├── frames/
│   ├── frame_0001.jpg                 # Extracted at 1 FPS
│   ├── frame_0002.jpg
│   └── ...
└── captions/
    ├── frame_captions.json            # Raw captions
    ├── frame_captions_sorted.json     # Sorted by timestamp
    ├── frame_captions_sorted_embeddings.jsonl  # Embedded captions
    ├── CES_logs.txt                   # Character/Event/Scene logs
    └── global_summary.txt             # Video summary
```

### Answer Format
```json
{
  "uid": "q1",
  "question": "...",
  "answer": "A",
  "frames": ["frames/frame_0001.jpg", "frames/frame_0002.jpg"],
  "reasoning": "..."
}
```

## Model Configuration

**Default models (configurable in each script):**
- LLM: `deepseek-ai/DeepSeek-V3.1` (reasoning)
- VLM: `meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8` (vision)
- Embeddings: OpenAI `text-embedding-3-small`

Models are queried through:
- Together API (for LLMs and VLMs)
- OpenAI API (for embeddings only)

## Important Implementation Details

### Async and Retry Logic
- All model queries use async with retry logic (exponential backoff)
- VLM queries batch images (default 30 per batch) with 60s timeout per image
- Critic and OS models have configurable max iterations (default 15)

### File Locking
- `search_frame_captions.py` uses `fcntl` for safe concurrent access to embedding queue files
- Prevents race conditions when multiple processes embed queries

### Frame Path Format
- Frames must be referenced as `frames/frame_XXXX.jpg` where XXXX is seconds (zero-padded to 4 digits)
- Example: `frames/frame_0102.jpg` is the frame at 102 seconds

### Caption Search
- Uses cosine similarity between query embedding and frame caption embeddings
- Returns top-k most similar captions with frame paths and timestamps
- Embedding cache stored in `embed_queries.json` to avoid re-embedding same queries

### Logs
- Pipeline writes detailed logs to `logs/log_video_<vid_id>_<uid>/log.log`
- Includes all LLM/VLM queries, responses, and tool calls for debugging

## Code Organization

### `/scripts` - Full pipeline with critic
Contains the complete research implementation with all three pipeline stages.

### `/demo` - Simplified demo without critic
Streamlined version for demonstrating the system on arbitrary videos. Uses free-form questions (no multiple choice).

### `/docs` - Project website
Jekyll site with research paper, blog post, and demo page.

### `/ipynb_stuff` - Jupyter notebooks
Analysis and experimentation notebooks (not part of main pipeline).

### `/longvideobench` - LongVideoBench adapter
Complete pipeline for the LongVideoBench benchmark with subtitle integration:
- `run_pipeline.py` - Main evaluation script for LongVideoBench dataset
- `lvb_os_model.py` - Modified OS model that uses enriched embeddings (captions + subtitles)
- `test_quick.py` - Quick test on 1 video with 2 questions
- `example_single_video.py` - Process custom video with custom questions
- `README.md` - Comprehensive documentation for LongVideoBench

**Key difference from LV-Bench:** LongVideoBench videos include subtitle files (SRT format) that are parsed and integrated with frame captions. The enriched captions enable semantic search over both visual content and spoken/written text, improving performance on dialogue-heavy questions.

## Common Patterns

### Adding a New Tool
1. Implement the tool function in appropriate module
2. Add tool description to `prompts.py`
3. Add tool handling in `os_model.py`'s iteration loop
4. Update response parsing to handle new tool JSON format

### Debugging Failed Questions
1. Check `logs/log_video_<vid_id>_<uid>/log.log` for full trace
2. Verify frames exist at `<vid_path>/frames/`
3. Verify embeddings exist at `<vid_path>/captions/frame_captions_sorted_embeddings.jsonl`
4. Check if CES logs and global summary exist

### Working with Different Video Datasets
- Videos in `scripts/videos/` are from LV-Bench evaluation set
- Videos in `scripts/videos_two/` are additional evaluation videos
- Each video directory must have frames extracted and captions generated before running pipeline

## Research Context

This pipeline was evaluated on **LV-Bench**, a benchmark for long-form video understanding. Key findings:
- ReACT framework alone: ~60% accuracy
- ReACT + Critic: ~65% accuracy (+5% improvement)
- Main challenge: variance due to LLM non-determinism
- Critic reduces variance by catching reasoning errors

The approach prioritizes semantic search over grep/pattern matching, and uses multi-granularity representations (frame/event/global) to balance detail and context.
