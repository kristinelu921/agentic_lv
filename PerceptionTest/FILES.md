# PerceptionTest Directory - File Descriptions

This document describes each file in the PerceptionTest directory and its purpose.

## Main Scripts

### `run_perceptiontest.py` (32 KB)
**Purpose**: Main evaluation script for Perception Test dataset

**Key Functions**:
- `extract_frames_at_fps()` - Extract video frames using ffmpeg
- `detect_scene_changes()` - Detect scene changes for smart captioning
- `get_frames_to_caption()` - Select frames around scene changes
- `setup_video_directory()` - Complete video preprocessing pipeline
- `format_perceptiontest_question()` - Format questions with 3 options
- `process_perceptiontest_question()` - Run pipeline on single question
- `run_perceptiontest_evaluation()` - Main evaluation loop

**Usage**:
```bash
python run_perceptiontest.py --config mc_question_val --max_videos 10
```

**Key Adaptations from VideoMME**:
- No YouTube download (videos pre-downloaded)
- 3 options instead of 4 (A, B, C)
- Answer ID (0, 1, 2) to letter conversion
- `video_name` instead of `video_id`

---

### `test_perceptiontest_quick.py` (1.3 KB)
**Purpose**: Quick test script to verify setup

**Features**:
- Tests on 2 videos, 2 questions each
- Disables critic for speed
- Outputs to `./test_output/`

**Usage**:
```bash
python test_perceptiontest_quick.py
```

**Expected Runtime**: 5-10 minutes

---

## Pipeline Components

### `caption_frames_os.py` (13 KB)
**Purpose**: Frame captioning using VLM

**Key Functions**:
- `caption_frame_with_os()` - Caption selected frames with VLM
- `create_logs()` - Generate CES logs and global summaries
- `CES_log_prompt()` - Prompt for character/event/scene logs
- `global_summary_prompt()` - Prompt for video summary
- `sort_captions()` - Sort captions by timestamp

**Models Used**: VLM (default: Llama-4-Maverick-17B)

**Input**: `frames/frame_XXXX.jpg`
**Output**: `captions/frame_captions.json`, `CES_logs.txt`, `global_summary.txt`

---

### `os_model.py` (24 KB)
**Purpose**: Original Solution model - main reasoning agent

**Architecture**: ReACT (Reasoning + Acting) loop with tools

**Key Components**:
- `Pipeline` class - Main OS model pipeline
- `query_model_iterative_with_retry()` - Iterative tool-calling loop
- Tool parsing and execution
- Scratchpad memory management

**Tools Available**:
1. `caption_search` - Semantic search over frame captions
2. `query_frames` - VLM analysis of specific frames

**Models Used**:
- LLM (default: DeepSeek-V3.1) for reasoning
- VLM for frame queries

**Max Iterations**: 15 (configurable)

---

### `os_model_tools.py` (12 KB)
**Purpose**: Tool definitions and schemas for OS model

**Contains**:
- Tool descriptions (what each tool does)
- Input/output schemas
- Tool validation logic

---

### `critic_model_os.py` (20 KB)
**Purpose**: Critic module for answer quality assessment

**Key Functions**:
- `CriticPipeline` class - Critic model pipeline
- `critic_assess()` - Assess answer quality
- Confidence scoring (0-100)
- Feedback generation

**Assessment Criteria**:
- Evidence frames match reasoning?
- Reasoning logically sound?
- Answer supported by visual evidence?

**Models Used**: Same LLM/VLM as OS model

**Threshold**: < 70% confidence triggers re-evaluation

---

### `critic_response.py` (30 KB)
**Purpose**: Re-evaluation module when critic confidence is low

**Key Functions**:
- `Pipeline` class - Critic response pipeline
- `query_model_iterative_with_retry()` - Re-evaluation loop
- `create_enhanced_prompt()` - Add critic feedback to prompt

**Workflow**:
1. Receive critic feedback
2. Create enhanced question with feedback
3. Re-run OS model with hints
4. Generate new answer

---

### `embed_frame_captions.py` (13 KB)
**Purpose**: Embed frame captions for semantic search

**Key Functions**:
- `embed_one()` - Embed captions from single video
- `batch_embed()` - Batch embedding for efficiency
- Query caching

**Model Used**: OpenAI `text-embedding-3-small`

**Input**: `captions/frame_captions_sorted.json`
**Output**: `captions/frame_captions_sorted_embeddings.jsonl`

---

### `search_frame_captions.py` (17 KB)
**Purpose**: Semantic search over frame captions

**Key Functions**:
- `search_captions()` - Find relevant frames for query
- `cosine_similarity()` - Compute similarity scores
- Query embedding with caching

**Algorithm**:
1. Embed search query (OpenAI)
2. Compute cosine similarity with all frame captions
3. Return top-k most similar frames

**Default**: Returns top 5 most relevant frames

---

### `model_example_query.py` (11 KB)
**Purpose**: Model API interface (Together AI + OpenAI)

**Key Functions**:
- `query_together()` - Query LLM/VLM via Together API
- `query_openai()` - Query embeddings via OpenAI API
- Async support with retry logic
- Rate limiting and error handling

**Supported Models**:
- LLMs: DeepSeek, Llama, Qwen, etc.
- VLMs: Llama-Vision, Qwen-VL, etc.
- Embeddings: OpenAI text-embedding-3

---

### `prompts.py` (14 KB)
**Purpose**: All system prompts for the pipeline

**Contains**:
- OS model system prompt
- Critic system prompt
- Critic response system prompt
- CES log generation prompt
- Global summary prompt
- Tool descriptions
- Response format instructions

---

## Documentation

### `README.md` (13 KB)
**Purpose**: Comprehensive documentation

**Sections**:
- Overview and architecture
- Installation and setup
- Dataset information
- Usage examples
- Output structure
- Model configuration
- Troubleshooting
- Advanced usage

---

### `QUICKSTART.md` (3.1 KB)
**Purpose**: Get started in 5 minutes

**Sections**:
1. Install dependencies
2. Setup API keys
3. Download videos
4. Quick test
5. Full evaluation

---

### `DIFFERENCES.md` (6.8 KB)
**Purpose**: VideoMME vs Perception Test comparison

**Sections**:
- Dataset differences
- Code adaptations
- Pipeline similarities
- Usage comparison
- Migration guide

---

### `FILES.md` (This File)
**Purpose**: Describe each file in the directory

---

## Configuration Files

### `requirements.txt` (537 bytes)
**Purpose**: Python dependencies

**Key Packages**:
- `together` - Together AI API
- `openai` - OpenAI API (embeddings)
- `torch`, `torchvision` - Deep learning
- `datasets` - HuggingFace datasets
- `pillow` - Image processing
- `tqdm` - Progress bars

**Install**: `pip install -r requirements.txt`

---

### `env.json.template` (54 bytes)
**Purpose**: Template for API keys

**Structure**:
```json
{
  "openai_key": "sk-...",
  "together_key": "..."
}
```

**Usage**: Copy to `env.json` and fill in your keys

---

## File Dependencies

```
run_perceptiontest.py
├── caption_frames_os.py
│   ├── model_example_query.py
│   └── prompts.py
├── os_model.py
│   ├── os_model_tools.py
│   ├── search_frame_captions.py
│   │   ├── embed_frame_captions.py
│   │   └── model_example_query.py
│   ├── model_example_query.py
│   └── prompts.py
├── critic_model_os.py
│   ├── model_example_query.py
│   └── prompts.py
├── critic_response.py
│   ├── search_frame_captions.py
│   ├── model_example_query.py
│   └── prompts.py
└── embed_frame_captions.py
    └── model_example_query.py
```

---

## Summary

| Category | Files | Total Size |
|----------|-------|------------|
| Main Scripts | 2 | 33 KB |
| Pipeline Components | 9 | 155 KB |
| Documentation | 4 | 23 KB |
| Configuration | 2 | < 1 KB |
| **Total** | **17** | **~240 KB** |

---

## Quick Reference

**Start here**: `QUICKSTART.md` → `test_perceptiontest_quick.py` → `run_perceptiontest.py`

**Modify behavior**: Edit `prompts.py` (system prompts) or `run_perceptiontest.py` (pipeline flow)

**Debug**: Check logs in `logs/log_video_<video_name>_<question_id>/`

**Customize models**: Change `--llm_model` and `--vlm_model` arguments

---

For detailed usage, see [README.md](README.md)
For quick start, see [QUICKSTART.md](QUICKSTART.md)
For comparisons, see [DIFFERENCES.md](DIFFERENCES.md)
