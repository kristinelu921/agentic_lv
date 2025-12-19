# 300-Question Evaluation Status

## Overview

Running evaluation on 300 questions from LV-Bench dataset with:
- **Full ground truth answers** for accuracy calculation
- **Comprehensive traces** for each question
- **OS Model** (ReACT framework) - Critic disabled for speed

## Current Status

**Running in background**
- Process ID: e1a0d5
- Output directory: `/resource/evaluation_results_300q/`
- Log file: `/resource/evaluation_log.txt`

## Progress Tracking

###Check current progress:
```bash
# Count completed traces
find /resource/evaluation_results_300q/traces -name "*_trace.json" | wc -l

# View latest checkpoint
ls -lht /resource/evaluation_results_300q/*.json | head -5

# Monitor live progress
tail -f /resource/evaluation_log.txt | grep "Processing\|Checkpoint\|COMPLETE"
```

### View intermediate results:
```bash
# Check latest checkpoint (saved every 10 questions)
cat /resource/evaluation_results_300q/results_checkpoint_*.json | jq '.[-1]'

# Calculate current accuracy
python3 -c "
import json
import glob

checkpoints = sorted(glob.glob('/resource/evaluation_results_300q/results_checkpoint_*.json'))
if checkpoints:
    with open(checkpoints[-1], 'r') as f:
        results = json.load(f)
    correct = sum(1 for r in results if r.get('os_correct'))
    print(f'Progress: {len(results)}/300 questions')
    print(f'Current accuracy: {correct}/{len(results)} = {correct/len(results)*100:.1f}%')
"
```

## Output Structure

```
/resource/evaluation_results_300q/
├── evaluation_results.json              # Final results (when complete)
├── results_checkpoint_10.json           # Checkpoint after 10 questions
├── results_checkpoint_20.json           # Checkpoint after 20 questions
├── ...
├── results_checkpoint_300.json          # Final checkpoint
└── traces/                              # Individual question traces
    ├── 00000000/
    │   ├── 55_trace.json               # Full trace for question 55
    │   ├── 56_trace.json
    │   └── ...
    ├── 00000001/
    │   ├── 113_trace.json
    │   └── ...
    └── ...
```

## Trace Format

Each trace file contains:
```json
{
  "metadata": {
    "video_id": "00000000",
    "question_id": "55",
    "timestamp": "2025-12-04T21:01:57.123Z",
    "timing": {
      "os_model": 2.45
    }
  },
  "question": {
    "text": "What year appears in the opening caption?...",
    "ground_truth": "D"
  },
  "os_model": {
    "uid": "55",
    "question": "...",
    "answer": "D",
    "reasoning": "Based on VLM query at frame_0020...",
    "evidence_frame_numbers": ["frames/frame_0020.jpg"]
  },
  "evaluation": {
    "os_correct": true,
    "final_correct": true
  }
}
```

## Results Format

Final `evaluation_results.json` will contain:
```json
{
  "metadata": {
    "timestamp": "2025-12-04T...",
    "videos_dir": "/resource/scripts/videos",
    "llm_model": "deepseek-ai/DeepSeek-V3.1",
    "vlm_model": "meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8",
    "use_critic": false
  },
  "metrics": {
    "summary": {
      "total_questions": 300,
      "total_time_seconds": 1234.56,
      "avg_time_per_question": 4.12,
      "errors": 0
    },
    "accuracy": {
      "os_correct": 195,
      "os_accuracy": 65.0,
      "final_correct": 195,
      "final_accuracy": 65.0,
      "improvement": 0.0
    },
    "per_video": {
      "00000000": {
        "total": 18,
        "correct": 12,
        "accuracy": 66.67
      },
      ...
    }
  },
  "results": [
    {
      "video_id": "00000000",
      "question_id": "55",
      "question": "What year appears...",
      "ground_truth": "D",
      "os_prediction": "D",
      "os_reasoning": "...",
      "os_frames": ["frames/frame_0020.jpg"],
      "os_correct": true,
      "final_prediction": "D",
      "final_correct": true,
      "timing": {"os_model": 2.45},
      "trace_file": "/resource/evaluation_results_300q/traces/00000000/55_trace.json"
    },
    ...
  ]
}
```

## Dataset Information

- **Source**: LV-Bench (Long-form Video Understanding Benchmark)
- **Total videos**: 44 videos from scripts/videos/
- **Total available questions**: 663 questions
- **Selected for evaluation**: 300 questions
- **Ground truth**: ✓ Available for all questions

## Models Used

- **LLM (Reasoning)**: deepseek-ai/DeepSeek-V3.1
- **VLM (Vision)**: meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8
- **Embeddings**: OpenAI text-embedding-3-large (for caption search)

## Pipeline Components

1. **Caption Search**: Semantic search over frame captions using embeddings
2. **VLM Query**: Visual question-answering on selected frames
3. **ReACT Loop**: Iterative reasoning with tool calling (max 15 iterations)
4. **Final Answer**: Parsed answer with evidence frames and reasoning

## Expected Completion Time

- Already completed questions (cached): ~0.01s each
- Fresh questions (need LLM/VLM): ~3-10s each
- **Estimated total**: 15-30 minutes for 300 questions

## How to View Final Results

Once complete, you'll see `evaluation_results.json`:

```bash
# View final metrics
cat /resource/evaluation_results_300q/evaluation_results.json | jq '.metrics'

# View per-video breakdown
cat /resource/evaluation_results_300q/evaluation_results.json | jq '.metrics.per_video'

# Export results to CSV
python3 -c "
import json
import csv

with open('/resource/evaluation_results_300q/evaluation_results.json', 'r') as f:
    data = json.load(f)

with open('results.csv', 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=['video_id', 'question_id', 'ground_truth', 'prediction', 'correct'])
    writer.writeheader()
    for r in data['results']:
        writer.writerow({
            'video_id': r['video_id'],
            'question_id': r['question_id'],
            'ground_truth': r['ground_truth'],
            'prediction': r['final_prediction'],
            'correct': r['final_correct']
        })
"
```

## Monitoring Script

To actively monitor progress:

```bash
cd /resource/scripts
python3 monitor_evaluation.py --output_dir /resource/evaluation_results_300q
```

This will show:
- Real-time progress updates
- Current accuracy
- ETA for completion
- Recent question results

## Notes

- **Traces**: All 300 question traces are being saved regardless of completion status
- **Checkpoints**: Results saved every 10 questions for safety
- **Ground Truth**: All questions have verified ground truth answers for grading
- **No Critic**: Critic module disabled to avoid path issues and speed up evaluation
- **Cached Answers**: Many questions use pre-computed OS model answers (very fast)
- **Fresh Questions**: Some questions require new LLM/VLM queries (slower)

## Created: 2025-12-04 21:10 UTC
