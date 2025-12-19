# Model Update - December 2025

## Summary

Updated the OpenAI Perception Test pipeline to use the latest and most powerful OpenAI models available as of December 2025.

## Changes Made

### Models Updated

**Previous (GPT-4o):**
- Text/Reasoning: `gpt-4o`
- Vision: `gpt-4o`

**New (Best Performance):**
- Text/Reasoning: `gpt-5.1` (flagship reasoning model)
- Vision: `gpt-4.1` (latest multimodal with major improvements)

### Why These Models?

**GPT-5.1:**
- OpenAI's flagship reasoning model (most powerful available)
- 26% less expensive than GPT-4o for median queries
- Superior performance on complex reasoning tasks
- Can optionally disable reasoning mode for speed (`reasoning_effort='none'`)

**GPT-4.1:**
- Latest multimodal model with major improvements
- Better coding and instruction following
- Enhanced long-context understanding
- Native vision support with improved accuracy

### Files Modified

1. **`run_perceptiontest_openai.py`**
   - Updated default models in function signature (line 590-591)
   - Updated argparse defaults (lines 799-806)
   - Updated docstring to reflect new models

2. **`README_OPENAI.md`**
   - Updated model descriptions
   - Updated expected performance estimates
   - Updated example commands

### Expected Performance Improvement

- Standard (DeepSeek + Llama): ~58-59%
- Earlier GPT-4o: ~65-70% (estimated)
- **GPT-5.1 + GPT-4.1: ~70-80%** (estimated)

Expected improvement: **+10-15% over standard**, **+5-10% over GPT-4o**

## Alternative Model Options

### Cost-Effective Option:
```bash
python3 run_perceptiontest_openai.py \
  --llm_model o3-mini \
  --vlm_model gpt-4.1-mini \
  --max_videos 50
```

### Balanced Option:
```bash
python3 run_perceptiontest_openai.py \
  --llm_model gpt-4.1 \
  --vlm_model gpt-4.1 \
  --max_videos 50
```

### Maximum Performance (Default):
```bash
python3 run_perceptiontest_openai.py \
  --llm_model gpt-5.1 \
  --vlm_model gpt-4.1 \
  --max_videos 50
```

## Output Directory Structure

**IMPORTANT:** Results are kept completely separate to preserve both traces and allow comparison:

- **OpenAI (GPT-5.1 + GPT-4.1):** `./perceptiontest_results_openai/`
- **Open-Source (DeepSeek + Llama):** `./perceptiontest_results_50/`

Each directory contains:
- Video directories with frames, captions, and embeddings
- `perceptiontest_results.json` - Detailed per-question results
- `perceptiontest_summary.json` - Aggregate statistics
- `logs/` - Full execution traces for debugging

## Next Steps

To run evaluation with the new models:

```bash
cd /resource/PerceptionTest

# Run on 5 videos for quick test
python3 run_perceptiontest_openai.py \
  --config mc_question_val \
  --max_videos 5

# Run on full 50 videos (same as open-source benchmark)
python3 run_perceptiontest_openai.py \
  --config mc_question_val \
  --max_videos 50
```

Results automatically saved to `./perceptiontest_results_openai/`

## References

- [GPT-5.1 Announcement](https://openai.com/index/gpt-5-1-for-developers/)
- [GPT-4.1 Announcement](https://openai.com/index/gpt-4-1/)
- [OpenAI Model Documentation](https://platform.openai.com/docs/models)
- [o3-mini API Access](https://help.openai.com/en/articles/10362446-api-access-to-o1-and-o3-mini)

---

**Date**: December 5, 2025
**Previous Models**: gpt-4o (text + vision)
**New Models**: gpt-5.1 (text) + gpt-4.1 (vision)
