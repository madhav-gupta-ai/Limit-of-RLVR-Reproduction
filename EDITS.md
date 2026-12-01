# Edits to the authors' code

All sampling and grading uses the authors' repository,
[LeapLabTHU/limit-of-RLVR](https://github.com/LeapLabTHU/limit-of-RLVR) at commit `79c348f`.
`setup.sh` clones it into `limit-of-RLVR/` and applies [patches/limit-of-RLVR.patch](patches/limit-of-RLVR.patch),
which holds the three edits below and nothing else. Rule: edit only where the repo cannot be used as intended
otherwise, and keep each edit to the fewest lines.

| # | File | Change | Why |
|---|------|--------|-----|
| 1 | `math/eval_math_nodes.sh` L114 | `init_model_path=""` → `init_model_path="$(cd ../../../.. && pwd)/models/$INIT_MODEL_PATH"` (the script has already done `cd examples/math_eval` on line 3) | The line is marked `YOU NEED TO CHANGE IT` by the authors. Resolves `--init_model <name>` to `models/<name>` at the root of this repo. |
| 2 | `math/eval_math_nodes.sh` L233-234 | removed the `--use_wandb` flag from the final `collect_results.py` call | Without a W&B key the run ends in an authentication error. The results CSV is still written. |
| 3 | `math/examples/math_eval/utils.py` `PROMPT_TEMPLATES` | added entry `r1-distill`: `<｜User｜>{input}\nPlease reason step by step, and put your final answer within \boxed{}.<｜Assistant｜><think>\n` | Add-on D samples DeepSeek-R1-Distill-Qwen-7B. The repo's `qwen-boxed` template tokenizes as plain text for the DeepSeek tokenizer, and `deepseek-r1` is the R1-Zero system prompt, not the Distill chat format. New entry only, nothing changed. |

Environment (not code edits), installed by `./setup.sh gpu`: `uv venv` with Python 3.10, `torch==2.4.0+cu124`,
`vllm==0.6.3`, `transformers<4.48`, then `pip install -e math/` as in the authors' README. Extra pins needed on top:
`pyarrow<15` (the repo's `datasets` 2.14 breaks on newer pyarrow) and `wandb matplotlib pandas` (imported by
`collect_results.py`).
