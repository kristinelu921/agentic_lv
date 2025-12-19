# LongVideoBench 200-Question Evaluation

## Status: RUNNING ✓

**Process ID**: Check `/resource/lvb_200q_pid.txt`
**Log File**: `/resource/lvb_200q_log.txt`
**Output Directory**: `/resource/longvideobench_results/`

## Scope

- **Questions**: 200 from LongVideoBench validation set
- **Videos**: 106 unique YouTube videos
- **Ground Truth**: ✓ All questions have correct answers
- **Traces**: ✓ Full traces saved for each question

## Pipeline Stages

### Phase 1: Video Processing (Per Video)
1. **Download** from YouTube (~30-60s per video)
2. **Extract frames** at 1 FPS (~10-30s)
3. **Caption frames** with VLM (~2-5 min per video)
4. **Download subtitles** (~10-20s)
5. **Integrate subtitles** with captions (~5s)
6. **Embed captions** for search (~30-60s)

**Estimated: 5-8 hours for 106 videos**

### Phase 2: Question Evaluation
7. **Run ReACT pipeline** on each question (~10-30s per question)
8. **Save traces** with full reasoning

**Estimated: 1-2 hours for 200 questions**

## Monitoring

### Check Progress

```bash
# Watch live log
tail -f /resource/lvb_200q_log.txt

# Check current stage
grep -E "Processing video|Evaluating Questions|Video.*100" /resource/lvb_200q_log.txt | tail -5

# Count processed videos
ls -d /resource/longvideobench_results/*/ 2>/dev/null | wc -l

# Count completed traces
find /resource/longvideobench_results/traces -name "*.json" 2>/dev/null | wc -l
```

### Check Current Status

```bash
# See what's happening now
tail -20 /resource/lvb_200q_log.txt

# Check if process is still running
ps aux | grep run_200q_evaluation.py | grep -v grep
```

### View Checkpoints

Results are saved every 10 questions:
```bash
ls -lht /resource/longvideobench_results/checkpoint_*.json

# View latest checkpoint accuracy
python3 << 'EOF'
import json, glob
checkpoints = sorted(glob.glob('/resource/longvideobench_results/checkpoint_*.json'))
if checkpoints:
    with open(checkpoints[-1]) as f:
        results = json.load(f)
    correct = sum(1 for r in results if r.get('final_correct'))
    print(f"Progress: {len(results)}/200 questions")
    print(f"Accuracy: {correct/len(results)*100:.1f}%")
else:
    print("No checkpoints yet - still processing videos")
EOF
```

## Output Structure

```
/resource/longvideobench_results/
├── longvideobench_200q_results.json  # Final results (when complete)
├── checkpoint_10.json                # Checkpoints every 10 questions
├── checkpoint_20.json
├── ...
├── traces/                           # Individual question traces
│   ├── [video_id]/
│   │   ├── [question_id]_trace.json
│   │   └── ...
│   └── ...
└── [video_id]/                       # Processed video directories
    ├── [video_id].mp4                # Downloaded video
    ├── [video_id].en.srt             # Subtitles
    ├── frames/
    │   ├── frame_0001.jpg
    │   └── ...
    └── captions/
        ├── frame_captions.json
        ├── frame_captions_enriched.json  # With subtitles!
        └── frame_captions_enriched_embeddings.jsonl
```

## Timeline Estimate

**Current Stage**: Video processing (Phase 1)
**Videos to process**: 106
**Questions to evaluate**: 200

| Stage | Time | Status |
|-------|------|--------|
| Download & process videos | 5-8 hours | IN PROGRESS |
| Evaluate questions | 1-2 hours | WAITING |
| **Total** | **6-10 hours** | - |

## What's Being Saved

### Per Question Trace
```json
{
  "metadata": {
    "video_id": "86CxyhFV9MI",
    "question_id": "86CxyhFV9MI_0",
    "timestamp": "2025-12-04T...",
    "timing": {"os_model": 12.34}
  },
  "question": {
    "text": "In the video, which subtitles appear...",
    "ground_truth": "B"
  },
  "os_model": {
    "answer": "B",
    "reasoning": "Based on caption search and VLM queries...",
    "evidence_frame_numbers": ["frames/frame_0045.jpg"]
  },
  "evaluation": {
    "os_correct": true,
    "final_correct": true
  }
}
```

### Final Results
```json
{
  "metadata": {
    "timestamp": "2025-12-04T...",
    "dataset": "LongVideoBench",
    "llm_model": "deepseek-ai/DeepSeek-V3.1",
    "vlm_model": "meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8"
  },
  "metrics": {
    "summary": {
      "total_questions": 200,
      "videos_processed": 106,
      "correct": 130,
      "accuracy": 65.0,
      "total_time_hours": 8.5
    },
    "per_category": {
      "TOS": {"total": 50, "correct": 32, "accuracy": 64.0},
      ...
    }
  },
  "results": [...]
}
```

## Stop/Restart

### Stop evaluation:
```bash
kill $(cat /resource/lvb_200q_pid.txt)
```

### Check if stopped:
```bash
ps -p $(cat /resource/lvb_200q_pid.txt) > /dev/null && echo "Running" || echo "Stopped"
```

### Restart (resumes from where it left off):
```bash
cd /resource/longvideobench
nohup python3 run_200q_evaluation.py > /resource/lvb_200q_log.txt 2>&1 &
echo $! > /resource/lvb_200q_pid.txt
```

## Key Features

1. **Subtitle Integration**: Captions enriched with subtitle text
2. **Semantic Search**: Embeddings for finding relevant frames
3. **Ground Truth**: All 200 questions have verified answers
4. **Full Traces**: Complete reasoning saved for every question
5. **Checkpoints**: Progress saved every 10 questions
6. **Resume**: Can restart and skip already-processed videos

## Models Used

- **LLM**: deepseek-ai/DeepSeek-V3.1 (reasoning)
- **VLM**: meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8 (vision + captioning)
- **Embeddings**: OpenAI text-embedding-3-small

## Expected Accuracy

Based on similar benchmarks:
- **OS Model (ReACT)**: ~55-60% on LongVideoBench
- With subtitle integration: potentially 2-5% boost

## Completion Notification

When done, you'll find:
- `longvideobench_200q_results.json` with final metrics
- 200 complete question traces
- All 106 processed video directories

The log will show:
```
================================================================================
EVALUATION COMPLETE
================================================================================
Total questions: 200
Correct: 130
Accuracy: 65.00%
Total time: 8.5 hours
...
```

---

**Started**: 2025-12-04
**Estimated Completion**: 6-10 hours
**Status**: ✓ RUNNING
