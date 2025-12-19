# EgoSchema Pipeline

This folder contains a complete pipeline for evaluating on the **EgoSchema** benchmark for egocentric long-form video understanding.

## Setup

1. **Install dependencies:**
   ```bash
   cd EgoSchema
   pip install -r requirements.txt
   ```

2. **Install system dependencies:**
   ```bash
   # ffmpeg for video processing
   sudo apt-get update && sudo apt-get install -y ffmpeg
   ```

3. **Create environment file:**
   ```bash
   cp env.json.template env.json
   # Edit env.json and add your API keys
   ```

   Your `env.json` should look like:
   ```json
   {
     "openai_key": "sk-...",
     "together_key": "..."
   }
   ```

## Usage

### Basic Evaluation

```bash
python run_egoschema.py /path/to/questions.json /path/to/videos_dir \
    --output_dir ./results \
    --max_videos 10
```

### Full Evaluation (with Critic)

```bash
python run_egoschema.py /path/to/questions.json /path/to/videos_dir \
    --output_dir ./results_with_critic
```

### Evaluation without Critic

```bash
python run_egoschema.py /path/to/questions.json /path/to/videos_dir \
    --output_dir ./results_no_critic \
    --no_critic
```

### Custom Models

```bash
python run_egoschema.py /path/to/questions.json /path/to/videos_dir \
    --llm_model "deepseek-ai/DeepSeek-V3.1" \
    --vlm_model "meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8"
```

## Dataset Format

### Questions File

The EgoSchema questions file should be a JSON file with the following structure:

```json
[
  {
    "q_uid": "00000000-0000-0000-0000-000000000001",
    "question": "What is the overall goal of the person in the video?",
    "option 0": "Preparing a meal",
    "option 1": "Cleaning the kitchen",
    "option 2": "Organizing groceries",
    "option 3": "Repairing appliances",
    "option 4": "Decorating the space",
    "answer": 0,
    "video_filename": "video_001.mp4"
  },
  ...
]
```

### Videos Directory

Organize your EgoSchema videos in a directory:

```
videos_dir/
├── video_001.mp4
├── video_002.mp4
└── ...
```

The `video_filename` field in the questions JSON should match the filenames in this directory.

## Output

Results are saved to the output directory:

- `egoschema_results.json` - Detailed results for each question
- `egoschema_summary.json` - Summary statistics
- `<q_uid>/` - Per-video directories with:
  - `frames/` - Extracted video frames (1 FPS)
  - `captions/` - Frame captions, CES logs, embeddings
  - `scene_changes.json` - Scene change detection results
  - `<q_uid>_answers.json` - Model predictions

## Pipeline Components

- `os_model.py` - Original Solution model (main reasoning agent)
- `critic_model_os.py` - Critic assessment module
- `critic_response.py` - Re-evaluation based on critic feedback
- `caption_frames_os.py` - Frame captioning with VLM
- `embed_frame_captions.py` - Caption embedding for semantic search
- `search_frame_captions.py` - Semantic search over captions
- `detect_scene_changes_visual.py` - Scene change detection
- `prompts.py` - All system prompts
- `model_example_query.py` - LLM/VLM query interface

## Notes

- EgoSchema uses 5-choice multiple-choice questions (A-E)
- Videos are egocentric (first-person perspective)
- Questions focus on high-level activity understanding and temporal reasoning
- Frame extraction is done at 1 FPS by default
- Scene change detection is used to intelligently select frames for captioning
- The critic module triggers re-evaluation when confidence < 70%
- All preprocessing is cached - rerunning skips already processed videos

## Dataset Information

EgoSchema is a benchmark for very long-form egocentric video understanding:
- Videos are 3+ minutes long (much longer than typical benchmarks)
- Questions require understanding the entire video to answer
- Focus on intent, planning, and high-level activity comprehension
- 5,000+ questions across diverse egocentric activities

For more information, visit: https://egoschema.github.io/
