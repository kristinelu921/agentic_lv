# CinePile Pipeline

This folder contains a complete pipeline for evaluating on the **CinePile** benchmark for cinematic long-form video understanding.

## Setup

1. **Install dependencies:**
   ```bash
   cd CinePile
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
python run_cinepile.py /path/to/questions.json /path/to/videos_dir \
    --output_dir ./results \
    --max_videos 10
```

### Full Evaluation (with Critic)

```bash
python run_cinepile.py /path/to/questions.json /path/to/videos_dir \
    --output_dir ./results_with_critic
```

### Evaluation without Critic

```bash
python run_cinepile.py /path/to/questions.json /path/to/videos_dir \
    --output_dir ./results_no_critic \
    --no_critic
```

### Custom Models

```bash
python run_cinepile.py /path/to/questions.json /path/to/videos_dir \
    --llm_model "deepseek-ai/DeepSeek-V3.1" \
    --vlm_model "meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8"
```

## Dataset Format

### Questions File

The CinePile questions file should be a JSON file with the following structure:

```json
[
  {
    "video_id": "movie_001",
    "question_id": "q1",
    "question": "What is the main character's motivation in this scene?",
    "options": ["Option A", "Option B", "Option C", "Option D"],
    "answer": "A",
    "video_filename": "movie_001.mp4"
  },
  ...
]
```

Alternative format (with `choices` and `correct_answer`):

```json
[
  {
    "video_id": "movie_001",
    "qid": "q1",
    "question": "What cinematographic technique is used here?",
    "choices": ["Close-up", "Wide shot", "Dutch angle", "Tracking shot"],
    "correct_answer": "C",
    "video_filename": "movie_001.mp4"
  },
  ...
]
```

### Videos Directory

Organize your CinePile videos in a directory:

```
videos_dir/
├── movie_001.mp4
├── movie_002.mp4
└── ...
```

The `video_filename` field in the questions JSON should match the filenames in this directory.

## Output

Results are saved to the output directory:

- `cinepile_results.json` - Detailed results for each question
- `cinepile_summary.json` - Summary statistics
- `<video_id>/` - Per-video directories with:
  - `frames/` - Extracted video frames (1 FPS)
  - `captions/` - Frame captions, CES logs, embeddings
  - `scene_changes.json` - Scene change detection results
  - `<video_id>_answers.json` - Model predictions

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

- Videos can be very long (movies, TV episodes) - processing may take significant time
- Uses symlinks instead of copying videos to save disk space
- Frame extraction is done at 1 FPS by default
- Scene change detection is used to intelligently select frames for captioning
- The critic module triggers re-evaluation when confidence < 70%
- All preprocessing is cached - rerunning skips already processed videos
- Supports multiple questions per video (grouped processing)

## Dataset Information

CinePile is a benchmark for understanding cinematic long-form content:
- Videos are movies, TV shows, and other cinematic content
- Questions cover plot, characters, events, themes, and cinematic techniques
- Requires understanding narrative structure and long-term dependencies
- Multiple-choice questions (typically 4-5 options)

## Performance Considerations

For very long videos:
- Frame extraction timeout is increased to 20 minutes
- Scene change detection timeout is increased to 20 minutes
- Consider using a machine with sufficient storage for frames
- Multiple videos can be processed in parallel on different machines

## Troubleshooting

**Out of memory during captioning:**
- Reduce `max_concurrent` parameter in `caption_frame_with_os()`
- Process fewer frames by increasing scene change threshold

**Slow processing:**
- Use faster models for captioning (smaller VLM)
- Increase scene change threshold to caption fewer frames
- Skip critic module with `--no_critic` flag

**Video file issues:**
- Ensure ffmpeg can read the video format
- Try converting to mp4 with: `ffmpeg -i input.mkv -c copy output.mp4`
