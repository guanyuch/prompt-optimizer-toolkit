# GEPA Prompt Optimizer (generic)

Reflective prompt optimization in a single notebook. Plug in your task,
seed prompt, and eval data; pick a task model and a reflector model; run.

## What it does

1. Evaluate the seed prompt on your eval set with the task model.
2. Sample failures, send them (with the current prompt + accuracy) to the
   reflector LLM, get back a revised prompt.
3. Re-evaluate. If better, accept; track best-so-far.
4. Repeat for N rounds. Optionally early-stop on plateau.
5. (Optional) Score the best prompt on a held-out validation set.
6. Save: `best_prompt.txt` + a full `run.json` with round-by-round history.

## What you edit

Just the **`# === CONFIG ===`** cell at the top of `notebook.py`:

```python
TASK = {
    "name": "my_task",
    "description": "what this model is doing",
    "input_modality": "image",   # or "text"
    "metric": "json_field",      # or "exact_match", "class_in_text"
    "json_field_path": "result.label",   # used if metric=="json_field"
    "vocabulary": [...],         # used if metric=="class_in_text"
}

def load_eval_data():
    # return [{"input": ..., "expected": ..., "id": ...}, ...]
    ...

SEED_PROMPT = "..."

TASK_MODEL = {
    "provider": "huggingface_local",       # OR "databricks_fmapi"
    "model_id": "Qwen/Qwen3-VL-8B-Instruct",
    # "endpoint": "databricks-meta-llama-4-maverick",  # for fmapi
    "max_new_tokens": 400,
    "temperature": 0.0,
    "image_max_side": 896,
}

REFLECTOR_MODEL = {
    "provider": "databricks_fmapi",
    "endpoint": "databricks-claude-sonnet-4-6",
    "max_tokens": 1500,
    "temperature": 0.4,
}

OPTIMIZER = {
    "n_rounds": 5,
    "n_failure_samples": 6,
    "reflection_mode": "replace",  # "replace" or "append"
    "early_stop_patience": 2,
    "seed": 42,
}
```

That's it. The rest is automatic.

## Choose your job config

| Setup | Job file | Why |
|---|---|---|
| Both task and reflector on FMAPI | `job_cpu.json` | No GPU needed |
| Task model 4B or smaller (HF local) | `job_a10.json` | 1× A10 fits |
| Task model 8B+ (HF local) | `job_8xh100.json` | needs multi-GPU |

## Run it

```bash
# 1. Edit experiments/gepa_optimizer/notebook.py CONFIG cell

# 2. Upload to workspace
databricks --profile=vlm workspace import \
  /Workspace/Users/<you>@databricks.com/medical-video-metagen/experiments/gepa_optimizer/notebook \
  --file experiments/gepa_optimizer/notebook.py \
  --format SOURCE --language PYTHON --overwrite

# 3. Submit (pick the right job file)
databricks --profile=vlm jobs submit \
  --json @experiments/gepa_optimizer/job_8xh100.json --no-wait

# 4. Poll until done; results land at OUTPUT_DIR/<task_name>/
```

## Examples of what to plug in

### Image classification (our default)
```python
TASK = {"input_modality": "image", "metric": "json_field",
        "json_field_path": "instruments[0].class", ...}
EVAL_DATA = [{"input": "/path/to/frame.jpg", "expected": "probe", "id": "frame_001"}, ...]
```

### Text sentiment
```python
TASK = {"input_modality": "text", "metric": "class_in_text",
        "vocabulary": ["positive", "negative", "neutral"], ...}
EVAL_DATA = [{"input": "Loved the product!", "expected": "positive"}, ...]
TASK_MODEL = {"provider": "databricks_fmapi",
              "endpoint": "databricks-meta-llama-3-3-70b-instruct", ...}
```

### Free-form generation graded by exact match
```python
TASK = {"input_modality": "text", "metric": "exact_match", ...}
EVAL_DATA = [{"input": "What is 2+2?", "expected": "4"}, ...]
```

## Lessons learned (from our arthroscopy run)

- **`reflection_mode="replace"` beats `"append"`.** Sonnet kept appending
  rules in our first GEPA run; the prompt grew 1,602 → 2,939 chars and
  accuracy regressed back to baseline. Replace mode rewrites cleanly.
- **One targeted reflection often gets most of the gain.** We saw +16pp
  in round 1 and zero further gains in rounds 2-4. The default
  `early_stop_patience=2` will catch this.
- **Hold-out a fraction (`HOLDOUT_FRAC=0.3`) to detect overfitting.**
  Without it you're optimizing to the noise in your eval set.
- **Keep failure-sample size small (5-6).** The reflector loses focus when
  shown many varied failures; 5-6 is enough to surface the dominant
  confusion.
- **Cost**: each round = N predictions on the task model + 1 reflector
  call. Reflector calls are ~$0.10-$0.30 each (Sonnet 4.5 with images).
  Total optimization typically <$5.

## Files

```
gepa_optimizer/
├── notebook.py       generic notebook (edit CONFIG cell, run)
├── job_8xh100.json   job spec for huggingface_local 8B+ task models
├── job_a10.json      job spec for huggingface_local ≤4B task models
├── job_cpu.json      job spec when both task + reflector are FMAPI
└── README.md         this file
```

Output structure (per task):
```
OUTPUT_DIR/<task_name>/
├── best_prompt.txt   the optimized prompt — copy/paste this
└── run.json          full history (round-by-round prompts, scores, predictions)
```
