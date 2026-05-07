# DSPy Prompt Optimizer (generic)

Real DSPy framework (>=2.5) wrapped in a parameterized notebook. Same
pattern as `gepa_optimizer/` — edit one CONFIG cell, run, get an optimized
program + a human-readable prompt export.

## What it does

1. Builds a `dspy.Signature` dynamically from your TASK config (input field,
   output field, vocabulary).
2. Wraps your task model (HF-local or Databricks FMAPI, image or text) as a
   custom `dspy.LM` that handles OpenAI-style messages with mixed text +
   image content.
3. Runs the optimizer of your choice:
   - **BootstrapFewShot** — bootstraps few-shot demos from successful traces
   - **BootstrapFewShotWithRandomSearch** — tries multiple demo combinations
   - **MIPROv2** — joint Bayesian optimization over instructions + demos
     (uses a `prompt_model` to propose candidate instructions)
   - **COPRO** — instruction-only optimization, no demos
4. Evaluates baseline vs optimized on a dev split.
5. Saves: the dspy program (`optimized_program.json`), a human-readable
   markdown export of the final instruction + demos
   (`optimized_prompt.md`), and a full run log (`run.json`).

## What you edit

Just the **`# === CONFIG ===`** cell:

```python
TASK = {
    "name": "my_task",
    "description": "what this model is doing",
    "input_modality": "image",                # "image" or "text"
    "input_field_name": "frame",
    "input_field_desc": "knee arthroscopy frame",
    "output_field_name": "instrument",
    "output_field_desc": "instrument class",
    "metric": "class_in_text",                # or "exact_match" or "json_field"
    "vocabulary": [...],                      # for class_in_text
    "json_field_path": None,                  # for json_field, e.g. "instruments[0].class"
}

def load_dataset():
    return [{"frame": "/path/img.jpg", "instrument": "probe", "id": "..."}, ...]

TRAIN_FRAC = 0.6
USE_CHAIN_OF_THOUGHT = False

TASK_MODEL = {
    "provider": "huggingface_local",          # or "databricks_fmapi"
    "model_id": "Qwen/Qwen3-VL-8B-Instruct",
    # "endpoint": "databricks-meta-llama-4-maverick",   # for fmapi
    "max_new_tokens": 400, "temperature": 0.0, "image_max_side": 896,
}

PROMPT_MODEL = {                              # only used by MIPROv2 / COPRO
    "provider": "databricks_fmapi",
    "endpoint": "databricks-claude-sonnet-4-6",
    "max_tokens": 2000, "temperature": 0.7,
}

OPTIMIZER = {
    "type": "BootstrapFewShot",               # or MIPROv2, COPRO, etc.
    "max_bootstrapped_demos": 4,
    "max_labeled_demos": 4,
    "max_rounds": 1,
    "num_candidate_programs": 6,              # BootstrapFewShotWithRandomSearch
    "num_candidates": 10,                     # MIPROv2
    "init_temperature": 1.4,                  # MIPROv2
    "breadth": 5, "depth": 3,                 # COPRO
}
```

## Pick the optimizer

| Optimizer | Cost | Best when |
|-----------|------|-----------|
| BootstrapFewShot | cheap (1 pass) | quick win, you just want demos picked |
| BootstrapFewShotWithRandomSearch | medium | which demo *combo* matters; small data |
| MIPROv2 | high (Bayesian search × N candidates) | most data + budget; want best result |
| COPRO | medium | tasks where instruction wording dominates; image LMs that ignore demos |

For small VLM tasks (like ours), MIPROv2 typically wins; for text classification,
BootstrapFewShotWithRandomSearch is a strong, cheap default.

## Choose your job config

| Setup | Job file |
|---|---|
| Both task and prompt models on FMAPI | `job_cpu.json` |
| Task model 4B or smaller (HF local)  | `job_a10.json` |
| Task model 8B+ (HF local)            | `job_8xh100.json` |

## Run it

```bash
# 1. edit experiments/dspy_optimizer/notebook.py CONFIG cell

# 2. upload
databricks --profile=vlm workspace import \
  /Workspace/Users/<you>@databricks.com/.../experiments/dspy_optimizer/notebook \
  --file experiments/dspy_optimizer/notebook.py \
  --format SOURCE --language PYTHON --overwrite

# 3. submit
databricks --profile=vlm jobs submit \
  --json @experiments/dspy_optimizer/job_8xh100.json --no-wait
```

## Output

```
OUTPUT_DIR/<task_name>/
├── optimized_program.json   the dspy program — load with `dspy.load(path)`
├── optimized_prompt.md      human-readable: instruction + demos extracted
└── run.json                 full log: baseline/optim scores, all predictions
```

To use the optimized program later:

```python
import dspy
dspy.configure(lm=...)   # your task LM
prog = dspy.Predict(MySignature)
prog.load(path_to_optimized_program_json)
result = prog(frame=...)
```

## Examples of CONFIG for different tasks

### Text sentiment classification with a 70B FMAPI model
```python
TASK = {
    "name": "sentiment", "description": "Classify review sentiment",
    "input_modality": "text",
    "input_field_name": "review", "input_field_desc": "product review text",
    "output_field_name": "sentiment", "output_field_desc": "sentiment class",
    "metric": "class_in_text",
    "vocabulary": ["positive", "negative", "neutral"],
}
TASK_MODEL = {"provider": "databricks_fmapi",
              "endpoint": "databricks-meta-llama-3-3-70b-instruct",
              "max_new_tokens": 50, "temperature": 0.0}
OPTIMIZER = {"type": "MIPROv2", "num_candidates": 10, ...}
# job_cpu.json
```

### JSON extraction with a small local model
```python
TASK = {
    "name": "address_extract", ...,
    "input_modality": "text",
    "metric": "json_field",
    "json_field_path": "address.zip",
}
TASK_MODEL = {"provider": "huggingface_local",
              "model_id": "Qwen/Qwen2.5-7B-Instruct", ...}
OPTIMIZER = {"type": "BootstrapFewShotWithRandomSearch", ...}
# job_a10.json
```

## When DSPy optimization disappoints

In our arthroscopy run (Track 7a), `BootstrapFewShot` matched baseline
(45.2%) — bootstrapped demos were the easy cases the model already got
right, so demos didn't teach the hard ones. For small data and image-heavy
tasks, **GEPA reflection** (`gepa_optimizer/`) frequently beats DSPy
bootstrap. Try both.

## Files

```
dspy_optimizer/
├── notebook.py        generic dspy notebook (edit CONFIG cell, run)
├── job_8xh100.json    HF-local 8B+
├── job_a10.json       HF-local ≤4B
├── job_cpu.json       FMAPI-only (task and prompt model both hosted)
└── README.md          this file
```
