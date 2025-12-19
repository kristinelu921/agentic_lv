# VideoMME Files Reference

Complete list of all files in this directory and their purposes.

## Documentation

| File | Purpose |
|------|---------|
| `README.md` | Comprehensive documentation with setup, usage, and troubleshooting |
| `QUICKSTART.md` | Quick start guide to get running in 5 minutes |
| `SCENE_CHANGES.md` | Guide to selective frame captioning (ffmpeg-based scene detection) |
| `VISUAL_SCENE_DETECTION.md` | **NEW** - Alternative scene detection using image embeddings (CLIP) |
| `FILES.md` | This file - reference for all files in the directory |
| `requirements.txt` | Python dependencies (updated with transformers, torchvision, etc.) |
| `env.json.template` | Template for API keys configuration |

## Main Scripts

| File | Purpose | Usage |
|------|---------|-------|
| `run_videomme.py` | Main evaluation script | `python run_videomme.py --max_videos 10` |
| `test_videomme_quick.py` | Quick test script (1 video, 2 questions) | `python test_videomme_quick.py` |

## Pipeline Components (Core)

| File | Purpose | Import Path |
|------|---------|-------------|
| `os_model.py` | Original Solution model - main reasoning agent with iterative tool calling | `from os_model import Pipeline` |
| `os_model_tools.py` | Tool implementations for OS model (search, VLM queries, etc.) | Imported by `os_model.py` |
| `critic_model_os.py` | Critic model that independently assesses OS model outputs | `from critic_model_os import CriticPipeline` |
| `critic_response.py` | Re-evaluation module triggered when critic confidence < 70% | `from critic_response import Pipeline` |

## Video Processing

| File | Purpose | Import Path |
|------|---------|-------------|
| `caption_frames_os.py` | Frame captioning using VLM, CES log generation, global summary | `from caption_frames_os import caption_frame_with_os` |
| `embed_frame_captions.py` | Embeds frame captions using OpenAI for semantic search | `from embed_frame_captions import main` |
| `search_frame_captions.py` | Semantic search over frame captions using cosine similarity | `from search_frame_captions import search_captions` |

## Utilities

| File | Purpose | Import Path |
|------|---------|-------------|
| `model_example_query.py` | Model query interface for LLMs and VLMs via Together API | `from model_example_query import query_llm, query_vlm` |
| `prompts.py` | All system prompts (initial, followup, critic, parsing, etc.) | `from prompts import initial_prompt, critic_vlm_prompt` |

## File Dependencies

### run_videomme.py depends on:
- caption_frames_os.py
- os_model.py
- critic_model_os.py
- critic_response.py
- embed_frame_captions.py

### os_model.py depends on:
- model_example_query.py
- search_frame_captions.py
- prompts.py
- os_model_tools.py (implicitly)

### critic_model_os.py depends on:
- model_example_query.py
- prompts.py
- critic_response.py

### critic_response.py depends on:
- os_model.py
- model_example_query.py
- search_frame_captions.py
- prompts.py

### caption_frames_os.py depends on:
- model_example_query.py

### search_frame_captions.py depends on:
- (OpenAI API for embeddings)

### embed_frame_captions.py depends on:
- (OpenAI API for embeddings)

## External Dependencies

### Python Packages (requirements.txt)
- `argparse` - Command-line argument parsing
- `asyncio` - Asynchronous programming
- `typing` - Type hints
- `together` - Together API client for LLMs/VLMs
- `google` / `google-genai` - Google AI services (optional)
- `openai` - OpenAI API for embeddings
- `torch` - PyTorch (for some models)
- `datasets` - HuggingFace datasets library
- `yt-dlp` - YouTube video downloader

### System Dependencies
- `ffmpeg` - Video frame extraction
- `python3.8+` - Python runtime

### API Keys (env.json)
- `openai_key` - OpenAI API key for embeddings
- `together_key` - Together API key for LLM/VLM queries

## Generated Files/Directories

When you run the pipeline, it creates:

```
output_dir/
├── videomme_results.json          # All question results
├── videomme_summary.json          # Summary statistics
└── <video_id>/                    # One per video
    ├── <video_id>.json            # Video metadata
    ├── <video_id>.mp4             # Downloaded video file
    ├── scene_changes.json         # **NEW** Scene change frame numbers
    ├── <video_id>_answers.json    # OS model predictions
    ├── <video_id>_critic_assessment.json  # Critic assessments
    ├── frames/                    # ALL frames at 1 FPS
    │   ├── frame_0001.jpg         # Frame at 0 seconds
    │   ├── frame_0002.jpg         # Frame at 1 second
    │   ├── ...
    │   └── frame_0600.jpg         # Frame at 599 seconds (10 min video)
    └── captions/                  # Video representations
        ├── frame_captions.json                      # Captions for ~70-140 frames (around scene changes)
        ├── frame_captions_sorted.json               # Sorted by frame number
        ├── frame_captions_sorted_embeddings.jsonl   # Embedded captions
        ├── CES_logs.txt                             # Character/Event/Scene logs
        └── global_summary.txt                       # Video summary
```

**Note:** The pipeline extracts ALL frames at 1 FPS but only captions frames around detected scene changes (~70-90% cost reduction). See [SCENE_CHANGES.md](SCENE_CHANGES.md) for details.

## Logs

Runtime logs are NOT stored in this directory. The pipeline components may write logs to:
- `logs/log_video_<vid_id>_<uid>/log.log` (if logger is configured)

## Not Included

These files from the main scripts/ directory are NOT needed for VideoMME:
- `one_question.py` - Specific to LV-Bench evaluation
- `grade_videos.py` - Grading utilities
- `logger.py` - Logging utilities (used only in test scripts)
- `token_tracker.py` - Token tracking (used only in test scripts)
- `construct_random_answers.py` - Test utility
- `clear_my_answers.py` - Cleanup utility
- `reformat.py` - Data reformatting utility

## File Sizes (Approximate)

| File | Size | Lines of Code |
|------|------|---------------|
| run_videomme.py | 22 KB | ~660 lines |
| critic_response.py | 30 KB | ~800 lines |
| os_model.py | 24 KB | ~650 lines |
| critic_model_os.py | 20 KB | ~550 lines |
| search_frame_captions.py | 17 KB | ~450 lines |
| prompts.py | 14 KB | ~350 lines |
| caption_frames_os.py | 13 KB | ~350 lines |
| embed_frame_captions.py | 13 KB | ~350 lines |
| os_model_tools.py | 12 KB | ~320 lines |
| model_example_query.py | 11 KB | ~300 lines |
| test_videomme_quick.py | 1.9 KB | ~75 lines |

**Total:** ~196 KB of Python code

## Usage Examples

### Basic Test
```bash
python test_videomme_quick.py
```

### Small Evaluation
```bash
python run_videomme.py --max_videos 5 --output_dir ./results
```

### Without Critic
```bash
python run_videomme.py --max_videos 10 --no_critic --output_dir ./results
```

### Custom Models
```bash
python run_videomme.py \
  --max_videos 5 \
  --llm_model "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo" \
  --vlm_model "meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8" \
  --output_dir ./custom_results
```

## Need Help?

1. Start with QUICKSTART.md for setup
2. Read README.md for detailed documentation
3. Check this file (FILES.md) for file purposes
4. Review the code comments in individual files
