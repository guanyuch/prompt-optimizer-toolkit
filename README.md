# Prompt Optimizer Toolkit

Two parameterized notebooks for optimizing LLM/VLM prompts on Databricks.
Same shape — edit one CONFIG cell, submit a job, get an optimized prompt.

| | [`gepa/`](./gepa) | [`dspy/`](./dspy) |
|---|---|---|
| **Technique** | GEPA-style reflective optimization | Real DSPy framework (BootstrapFewShot / MIPROv2 / COPRO) |
| **How it works** | Run prompt → identify failures → ask a stronger LLM (e.g. Claude Sonnet) to *propose* a revised prompt → re-run → keep best | Build a `dspy.Signature`, wrap your task model as a custom `dspy.LM`, run a teleprompter to bootstrap demos / search instructions |
| **Best for** | Small data + image VLMs where targeted rewrites matter most | Larger data + tasks where in-context demos teach hard cases |
| **Cost per round** | 1 reflector call (~$0.10–$0.30 for Sonnet w/ images) | Depends on optimizer (BootstrapFewShot is 1 pass; MIPROv2 is N candidates) |

## What's the same in both

- **One CONFIG cell** at the top of `notebook.py` — task description, eval
  data loader, seed prompt, task model, optimizer.
- **Provider abstractions**: `huggingface_local` (Qwen-VL etc.) or
  `databricks_fmapi` (hosted Claude/GPT/Gemini/Llama).
- **Modality support**: `image` or `text`.
- **Metric options**: `exact_match`, `class_in_text`, `json_field`.
- **Job templates**: `job_cpu.json` / `job_a10.json` / `job_8xh100.json`
  — pick by your task model size.

## Quick start

```bash
# clone
git clone git@github.com:guanyuch/prompt-optimizer-toolkit.git
cd prompt-optimizer-toolkit

# pick a flavour, edit its CONFIG cell
$EDITOR gepa/notebook.py        # or dspy/notebook.py

# upload + submit (one-time per change)
PROFILE=<your-databricks-profile>
WS=/Workspace/Users/<you>@databricks.com/prompt-optimizer-toolkit

databricks --profile=$PROFILE workspace mkdirs $WS/gepa
databricks --profile=$PROFILE workspace import \
    $WS/gepa/notebook --file gepa/notebook.py \
    --format SOURCE --language PYTHON --overwrite

databricks --profile=$PROFILE jobs submit \
    --json @gepa/job_8xh100.json --no-wait
```

Results land at `OUTPUT_DIR/<task_name>/` in your configured Volume:
`best_prompt.txt` (or `optimized_prompt.md` for DSPy) plus a full `run.json`
with round-by-round history.

## Provenance

Built and validated as part of an arthroscopy-instrument-ID experiment on
Databricks. On a 31-frame eval set with Qwen3-VL-8B as the task model:

| Technique | Score | Lift over baseline |
|---|---|---|
| Baseline (naive prompt) | 35.5% | — |
| Manual prompt grid search | 50.0% | +14.5pp |
| LoRA fine-tune (72 examples) | 48.4% | +12.9pp |
| DSPy BootstrapFewShot | 45.2% | +9.7pp |
| **GEPA (1 round of reflection)** | **63.3%** | **+27.8pp** |

The single targeted Sonnet 4.5 revision moved a small open-weight VLM from
behind every frontier model to ahead of all but Sonnet 4.5 itself — at a
cost of one Sonnet call (~$0.20). Both optimizers in this repo are
techniques you can drop into other tasks; the result above just shows
the spread on one concrete benchmark.

## Lessons baked into the defaults

- **`reflection_mode="replace"`** in GEPA — appending rules across rounds
  bloated prompts and regressed accuracy in our run. Replace mode rewrites
  cleanly.
- **`early_stop_patience=2`** — most gain often comes in round 1.
  Early stop saves compute.
- **Visual-feature dictionaries beat chain-of-thought** for small VLMs —
  CoT eats output tokens and produces unstructured prose. Most useful prompts
  describe what each class *looks like*, not what it's *called*.
- **DSPy's BootstrapFewShot bootstraps the easy cases** — it picks demos
  from successful traces, which by definition are the cases the model
  already gets right. For hard cases, GEPA's targeted reflection is more
  powerful.

## License

MIT. See `LICENSE`.
