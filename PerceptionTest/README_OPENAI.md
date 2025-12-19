# Perception Test Evaluation - OpenAI Version

This is the OpenAI-powered version of the Perception Test evaluation framework.

## Key Differences from Standard Version

**API Provider:**
- Standard version: Together API (DeepSeek-V3.1 + Llama-4-Maverick)
- **OpenAI version: OpenAI API (GPT-5.1 for reasoning + GPT-4.1 for vision)**

**Models Used (Updated Dec 2025):**
- **Text/Reasoning**: `gpt-5.1` (OpenAI's flagship reasoning model, most powerful available)
- **Vision**: `gpt-4.1` (latest multimodal model with major improvements in coding, instruction following, and long-context)
- **Embeddings**: `text-embedding-3-small` (OpenAI - used in both versions)

## Setup

1. Ensure you have an OpenAI API key in `env.json`:
```json
{
  "openai_key": "sk-...",
  "together_key": "..."
}
```

2. Install dependencies (same as standard version):
```bash
pip install openai datasets huggingface_hub opencv-python pillow tqdm
```

## Usage

**Run 5-video test:**
```bash
python3 run_perceptiontest_openai.py \
  --config mc_question_val \
  --videos_dir ./perceptiontest_videos/videos \
  --max_videos 5
```
Results saved to: `./perceptiontest_results_openai/`

**Run 50-video evaluation:**
```bash
python3 run_perceptiontest_openai.py \
  --config mc_question_val \
  --videos_dir ./perceptiontest_videos/videos \
  --max_videos 50
```
Results saved to: `./perceptiontest_results_openai/`

**Custom models (if using different OpenAI models):**
```bash
python3 run_perceptiontest_openai.py \
  --llm_model o3-mini \
  --vlm_model gpt-4.1-mini \
  --max_videos 10
```

## File Structure

The OpenAI version uses separate files with `_openai` suffix:
- `run_perceptiontest_openai.py` - Main evaluation script
- `model_example_query_openai.py` - OpenAI API wrapper
- `os_model_openai.py` - ReACT reasoning module
- `critic_model_os_openai.py` - Critic assessment module
- `critic_response_openai.py` - Re-evaluation module
- `caption_frames_os_openai.py` - Frame captioning module
- `prompts_openai.py` - System prompts

## Cost Considerations

OpenAI GPT-4o is more expensive than open-source models:
- **Input**: ~$2.50-5 per 1M tokens
- **Output**: ~$10-15 per 1M tokens
- **Vision**: Additional cost per image

Estimated cost for 50 videos: **$20-50** depending on video length and question complexity.

## Expected Performance

Latest OpenAI models (GPT-5.1 + GPT-4.1) should significantly outperform both open-source models and earlier GPT-4o:
- Standard (DeepSeek + Llama): ~58-59%
- Earlier GPT-4o: ~65-70% (estimated)
- **GPT-5.1 + GPT-4.1: ~70-80%** (estimated - best performance)

## Output Directory Structure

**OpenAI Results:** `./perceptiontest_results_openai/`
- Video directories with frames, captions, embeddings
- `perceptiontest_results.json` - Detailed per-question results
- `perceptiontest_summary.json` - Aggregate statistics
- `logs/` - Execution traces for each question

**Standard (Open-Source) Results:** `./perceptiontest_results_50/`
- Same structure as above, using DeepSeek + Llama models

## Comparing Results

```bash
# Run both versions on same videos
python3 run_perceptiontest.py --max_videos 10
python3 run_perceptiontest_openai.py --max_videos 10

# Compare results
python3 << 'EOF'
import json
std = json.load(open('./perceptiontest_results_50/perceptiontest_summary.json'))
oai = json.load(open('./perceptiontest_results_openai/perceptiontest_summary.json'))
print(f"Standard (DeepSeek+Llama): {std['final_accuracy']:.1f}%")
print(f"OpenAI (GPT-5.1+GPT-4.1):  {oai['final_accuracy']:.1f}%")
print(f"Improvement: +{oai['final_accuracy']-std['final_accuracy']:.1f}%")
EOF
```
