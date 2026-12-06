# Limit of RLVR: a reproduction

This repository reproduces the main math results of Yue et al., *"Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?"* ([arXiv:2504.13837](https://arxiv.org/abs/2504.13837), NeurIPS 2025 oral). The paper finds that reinforcement learning with verifiable rewards (RLVR) makes a model better at pass@1 but narrows the set of problems it can solve at all, so that the base model overtakes it when both are given many attempts. We sampled about 73,000 graded solutions from three Qwen2.5-based model pairs with the authors' own evaluation code, rebuilt four of the paper's figures from them, and added four experiments of our own. All samples are committed, so every number can be recomputed on a CPU.

Course project for **CSC_53432_EP Large Language Models (2026)** at **École Polytechnique, Paris**, taught by **Professor Guokan Shang**. 
Full project report included and available at [REPORT.md](REPORT.md).

A study by Matthieu El Rassi, Madhav Gupta and Taline Ouayjan.

The slides from the 20-minute talk are in [slides/slides.html](slides/slides.html): open the file in a browser and step through with the arrow keys.

## How it works

![pass@k on AIME24, Qwen2.5-7B vs SimpleRL-Zoo, N=512](results/aime24_passk_N512.png)

Each model answers every benchmark problem N times. The authors' grader marks each answer right or wrong, and pass@k (the chance that at least one of k answers is right) is computed for every k up to N with the unbiased estimator of Chen et al. (2021). Sampling runs in chunks of 32 answers per problem and one seed; N/32 chunks with seeds 1, 2, 3, … are concatenated to reach N.

| Setting | Value |
|---|---|
| Model pairs (base → trained) | Qwen2.5-7B → SimpleRL-Zoo (RL); Qwen2.5-Math-7B → Oat-Zero (RL); Qwen2.5-Math-7B → R1-Distill (distilled) |
| Benchmarks | AIME24 (30 problems, N=512), AMC23 (40 problems, N=128) |
| Sampling | temperature 0.6, top-p 0.95, zero-shot, SimpleRL prompt (`qwen-boxed`) |
| Max response tokens | 16,000; 3,000 for the 4k-context Math-7B models |
| Hardware | one RTX 3090 per chunk, 77 chunks, about 55 GPU-hours |

Sampling and grading use [LeapLabTHU/limit-of-RLVR](https://github.com/LeapLabTHU/limit-of-RLVR) at a pinned commit, with three small edits listed in [EDITS.md](EDITS.md). The chunks were spread over four lab servers; [runs/](runs/README.md) has the job list each one worked through.

## Setup

Python 3.10:

```
pip install -r requirements.txt
./setup.sh
```

`setup.sh` clones the authors' code into `limit-of-RLVR/` and applies [patches/limit-of-RLVR.patch](patches/limit-of-RLVR.patch); `passk.py` and `ppl.py` import from it. That is all the CPU analysis needs (on Windows, run it in Git Bash with `PYTHONUTF8=1` set, since the sample files are UTF-8). To sample new chunks or run the perplexity scorer, `./setup.sh gpu` also builds the sampling environment (Linux, CUDA 12.4, vLLM 0.6.3) in `env/` and downloads the five models (about 15 GB each; pass model names to download only some).

## Usage

Recompute the figures from the committed samples (written to `results/`):

```
python scripts/passk.py 16 aime24            # Fig. 2, pass@k at N=512
python scripts/passk.py 16 aime24 math       # Fig. 11, Qwen2.5-Math-7B vs Oat-Zero
python scripts/overlap.py 4 amc23            # Fig. 5 / Table 2, problems solved by each model
python scripts/addons.py 16 aime24           # add-ons A and B: maj@k, answer entropy, pass@tokens
python scripts/guess_floor.py aime24         # add-on C: answer-only guessing floor
python scripts/ppl.py math                   # add-on D: perplexity under the base (GPU; no argument = Fig. 6)
```

| Option | Meaning |
|---|---|
| `<seeds>` | number of 32-sample chunks to read per model, so N = 32 × seeds (default: 2) |
| `aime24` / `amc23` | benchmark (default: `aime24`) |
| `7b` / `math` | model pair: Qwen2.5-7B vs SimpleRL-Zoo, or Qwen2.5-Math-7B vs Oat-Zero (default: `7b`) |

`guess_floor.py` takes only the benchmark, and `ppl.py` only the pair. Sample more chunks on a GPU with:

```
scripts/run_chunks.sh runs/roussette.txt     # one line per chunk; chunks already in samples/ are skipped
```

## Results

| Experiment | Paper | This reproduction | Verdict |
|---|---|---|---|
| Fig. 2, AIME24 (7B pair) | base overtakes RL at large k | crossover at k≈64–128; 66.7% vs 63.3% at k=512 | reproduced |
| Fig. 2, AMC23 (7B pair) | same | crossover at k≈32–64; 97.5% vs 92.5% at k=128 | reproduced |
| Fig. 5 / Table 2 | RL's solvable set ⊂ base's | AIME24: 3 base-only vs 2 RL-only problems (each solved 1/512 times) | reproduced |
| Fig. 6 | RL answers look natural to the base | median perplexity 1.11 (RL) vs 1.15 (base's own) | reproduced |
| Fig. 11 (Math-7B pair) | base overtakes RL | Oat-Zero still 10 points ahead at k=512 (80.0% vs 70.0%) | not reproduced |
| A: majority vote | — | maj@k plateaus early; RL stays ahead; RL answers carry 3.8 vs 5.4 bits of entropy | supports the paper |
| B: pass@tokens | — | per generated token the base overtakes even earlier | supports the paper |
| C: guessing floor | — | 16-token guessing reaches 13% at k=512 on AIME24, against 67% with reasoning | large-k success is not guessing |
| D: distilled model | distillation adds new reasoning | median perplexity 1.87 for R1-Distill vs 1.10 for Oat-Zero under the same base | supports the paper |

The paper's central claim holds for the Qwen2.5-7B pair on both benchmarks. Three separate measurements point to the same mechanism: which problems get solved, how varied the final answers are, and how the base model scores the RL model's text. Fig. 11 is the exception. Our 3,000-token cap cut off 12% of the base model's answers against 6% of Oat-Zero's, and we used a different prompt from the paper's for that pair, so the result is reported as not reproduced at our budget and settings. Results come from one set of N samples per model, and N is half the paper's on AIME24. [REPORT.md](REPORT.md) has the full figures, tables and caveats.

## License

The code is released under the [MIT License](LICENSE), © 2026 Madhav Gupta. The authors' evaluation code (fetched by `setup.sh`, not included here), the models and the AIME24 and AMC23 problems remain the property of their respective owners.
