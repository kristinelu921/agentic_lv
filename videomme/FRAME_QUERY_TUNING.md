# How to Encourage More VLM Frame Queries

This document explains the changes made to encourage the LLM to query more frames via VLM for more thorough video analysis, while letting the model decide based on confidence.

## Changes Made

### 1. Enhanced `followup_prompt()` in prompts.py (Line 33-65)

**Key Changes:**
- Changed frame suggestion from "30 or 40 frames" to **"30-50+ frames if unsure"**
- Added guidance: **"If you're uncertain or need more evidence, query more frames rather than fewer"**
- Changed FINAL_ANSWER condition from prescriptive requirements to: **"ONLY if you're CONFIDENT and have sufficient VLM evidence"**
- Added: **"If you are AT ALL unsure, or feel you haven't examined enough frames, you should query more frames first"**
- Changed frame requirement from "AT LEAST 30-50 frames minimum" to **"include enough frames that a separate entity could verify your answer"**

**Impact:** LLM decides frame count based on confidence, with gentle encouragement to query more when uncertain.

### 2. Enhanced `finish_prompt()` in prompts.py (Line 67-82)

**Key Changes:**
- Removed hard minimum frame requirements
- Changed to guidance-based: **"Include enough frames that a separate entity could verify your answer"**
- Added tip: **"If you feel uncertain or only examined a small number of frames, consider querying more frames"**

**Impact:** Model decides frame count based on sufficiency of evidence, not arbitrary numbers.

### 3. Enhanced `initial_prompt()` in prompts.py (Line 5-30)

**Key Changes:**
- Removed prescriptive "50-100+ frames" requirement
- Changed to supportive tip: **"If you're uncertain, query more frames to build confidence"**
- Kept focus on planning but removed rigid numerical expectations

**Impact:** Sets up mindset for thoroughness without imposing strict requirements.

### 4. Increased VLM Batch Size in model_example_query.py (Line 40)

**Key Changes:**
- Changed `batch_size` parameter from **30 to 50**

**Impact:** Allows processing up to 50 frames per API batch, enabling more efficient large-scale queries.

## Expected Behavior Changes

### Before Changes:
- LLM typically queried 10-30 frames per VLM call
- Often satisfied with single small frame window
- Would finalize answer after examining ~20 frames total
- Example from logs: Video 001 queried only 10 frames (40-49)

### After Changes:
- LLM should query **30-50 frames per VLM call when uncertain** (lets model decide)
- Will be encouraged to query more frames rather than fewer if unsure
- Will check confidence before finalizing - if uncertain, query more
- Should consider evidence sufficiency rather than hitting arbitrary numbers
- Final answers include enough frames to verify the answer (model decides count)

## Testing the Changes

Run a test to verify increased frame usage:

```bash
python run_videomme.py --subset test --output_dir ./test_more_frames --max_videos 1 --max_questions_per_video 1 --no_critic
```

Check the logs for:
1. **Number of frames in VLM_QUERY calls** - should vary based on confidence (20-50 frames typical)
2. **Number of VLM_QUERY iterations** - should increase when model is uncertain
3. **Frames in FINAL_ANSWER** - should include sufficient evidence (varies by question)
4. **Look for "uncertain" keywords** - model should self-reflect on confidence

## Cost Implications

**Important:** These changes may increase API costs moderately:
- **1.5-3x more VLM queries** per question (model-dependent)
- **2-3x more frames** processed when model is uncertain
- Estimated cost increase: **50-150% per video** (varies by question difficulty)

**Tradeoff:** Better accuracy on difficult questions vs. moderate cost increase. Easy questions may not see significant cost changes.

**Key difference:** Model-driven approach means costs scale with question difficulty, not uniformly.

## Tuning Parameters

If you want to adjust the aggressiveness:

### More Conservative (Current is already moderate):
In `prompts.py`, change:
- `30-50+ frames if unsure` → `20-30 frames if unsure`
- Remove uncertainty prompts to make model more decisive

### More Aggressive (Force More Frames):
In `prompts.py`, change:
- `30-50+ frames if unsure` → `40-60 frames per call`
- Add explicit minimums: `query at least 40 frames before finalizing`
- Change "if you're CONFIDENT" to "if you have examined 50+ frames and are CERTAIN"

In `model_example_query.py`, change:
- `batch_size=50` → `batch_size=100` (if API allows)

## Monitoring Frame Usage

Add this to your analysis script to track frame counts:

```python
import json

with open("videomme_results.json") as f:
    results = json.load(f)

frame_counts = []
for result in results:
    if "os_frames" in result:
        frame_counts.append(len(result["os_frames"]))

print(f"Average frames per question: {sum(frame_counts) / len(frame_counts):.1f}")
print(f"Min: {min(frame_counts)}, Max: {max(frame_counts)}")
print(f"Median: {sorted(frame_counts)[len(frame_counts)//2]}")
```

## Reverting Changes

If you want to revert to the original conservative behavior:

```bash
cd /resource/videomme
git diff prompts.py model_example_query.py  # Review changes
git checkout prompts.py model_example_query.py  # Revert
```

## Additional Strategies (Not Implemented)

If you need even more frame coverage, consider:

1. **Reduce caption search iterations**: Make the LLM go straight to VLM after initial caption search
2. **Increase max_iterations**: In os_model.py, increase iteration limit from 15 to 20-25
3. **Add frame coverage penalties**: Penalize the LLM for examining < 50 frames
4. **Multi-pass querying**: Force 2-3 separate VLM queries before allowing FINAL_ANSWER

## Summary

These changes encourage more thoughtful VLM frame querying by:
1. **Guidance-based approach**: Suggests 30-50+ frames when uncertain, lets model decide
2. **Confidence-driven decisions**: Query more frames if unsure, fewer if confident
3. **Evidence sufficiency focus**: Include enough frames to verify answer, not arbitrary minimums
4. **Larger batch sizes** (50 instead of 30) to support larger queries when needed
5. **Uncertainty prompts**: "If you feel uncertain, query more frames"

The LLM should now query more frames on difficult/ambiguous questions while maintaining efficiency on clear-cut questions. Expected increase: 50-150% more frames on challenging questions, minimal change on easy ones.
