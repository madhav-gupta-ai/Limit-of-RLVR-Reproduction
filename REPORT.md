# Reproducing "Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?" (Yue et al., 2025)

Course project, LLM course, October 2026. Everything below was run between 13 and 17 October 2026 on four lab
servers with one RTX 3090 each, using the authors' own evaluation code. This report walks through what we did, in
the order we did it, and what came out. It assumes you have read the paper; Section 1 only restates the parts we need.

**In one paragraph.** We reproduced the paper's central result (Fig. 2): the RL-trained model is better when you
sample once, but the base model catches up and overtakes it when you sample many times, on both AIME24 and AMC23.
We reproduced the problem-level explanation (Fig. 5 / Table 2): nearly every problem the RL model can solve, the base
can also solve, but not the other way round. We reproduced the perplexity result (Fig. 6): the RL model's solutions
are text the base model finds perfectly natural. We did **not** reproduce Fig. 11 (Qwen2.5-Math-7B vs Oat-Zero),
where the RL model stays ahead even at 512 samples; we explain why our setting is harsher for that base model.
On top of the paper we added four experiments: majority voting and answer diversity, accuracy per generated token,
a "guessing floor" to check that large-k success is not number guessing, and a perplexity test of a *distilled* model
(which behaves exactly opposite to the RL model, as the paper predicts).

---

## 1. Background: the claim and how it is measured

**The claim.** Reinforcement learning with verifiable rewards (RLVR) makes a model better at getting the answer
right on the first try, but it does not teach the model anything it could not already do. It re-weights the model's
own distribution towards paths that get rewarded, so the set of problems the model can *ever* solve shrinks or at
best stays the same. Distillation from a stronger teacher is different: it can add new reasoning.

**The measurement: pass@k.** Sample N answers per problem. pass@k is the probability that at least one of k
randomly chosen answers (out of the N) is correct, averaged over problems. pass@1 is ordinary accuracy. pass@k for
large k measures *coverage*: which problems the model can solve at all if you let it try k times. The paper (and we)
use the unbiased estimator of Chen et al. (2021), implemented in the authors' `pass@k.py`, so a curve for k up to N
comes from one set of N samples.

**What to expect if the claim is true.** The RL curve starts higher (better pass@1), but it is flatter; the base
curve starts lower but climbs more steeply, crosses the RL curve somewhere between k=16 and k=256, and ends higher.

**The figures we targeted.**
- Fig. 2: pass@k curves, base vs RL, on math benchmarks (we used Qwen2.5-7B vs SimpleRL-Zoo on AIME24 and AMC23).
- Fig. 5 / Table 2: which problems each model solves at least once.
- Fig. 6: perplexity of the RL model's responses measured by the base model.
- Fig. 11: a second, stronger pair, Qwen2.5-Math-7B vs Oat-Zero, on AIME24.
- Fig. 7 (indirectly, via our add-on D): distillation adds new reasoning, RL does not.

---

## 2. How we ran things

### 2.1 Code, models, settings
We used the authors' repository (`limit-of-RLVR` at commit `79c348f`, fetched by `setup.sh`) exactly as its README
shows: `eval_math_nodes.sh` samples with vLLM 0.6.3 and grades with the authors' grader. We made three small edits
to it (a model path, removing a W&B upload, and one added prompt template), all listed in `EDITS.md` and applied
as `patches/limit-of-RLVR.patch`. Settings are the paper's: temperature 0.6, top-p 0.95, zero-shot, the SimpleRL prompt (the repo's
`qwen-boxed` template: system "You are a helpful assistant.", user: question + "Please reason step by step, and put
your final answer within \boxed{}."). Maximum response length 16,000 tokens (paper: 16,384), except for models whose
context window is only 4,096 tokens, where we used 3,000 (Section 6).

| pair | base model | RL model | trained how | used for |
|---|---|---|---|---|
| 7B | Qwen2.5-7B | Qwen-2.5-7B-SimpleRL-Zoo | GRPO on math, from the base | Fig. 2, Fig. 5, Fig. 6, add-ons A/B/C |
| Math-7B | Qwen2.5-Math-7B | Qwen2.5-Math-7B-Oat-Zero | Dr. GRPO on math, from the base | Fig. 11, add-on D |
| distilled | Qwen2.5-Math-7B | DeepSeek-R1-Distill-Qwen-7B (not RL: fine-tuned on R1 traces) | distillation | add-on D |

Benchmarks: AIME24 (30 problems, integer answers 0–999) and AMC23 (40 problems, mostly small integers).

### 2.2 Chunks, seeds and N
One run of the authors' script with `n_sampling 32` gives 32 responses per problem for one random seed. We call
that a **chunk** (960 graded responses on AIME24, 1,280 on AMC23, about 4 MB of text). To reach N samples per
problem we ran N/32 chunks with seeds 1, 2, 3, … and concatenated them; the pass@k estimator does not care how the N
samples were produced. A chunk is also the unit of loss: a chunk killed halfway leaves nothing, and gets rerun.

**Grading and truncated responses.** The grader takes the content of the last `\boxed{}` if there is one; otherwise
it falls back to the last number in the text. A response that hits the token limit is graded like any other, so it
counts as an attempt and is almost always wrong. Nothing is filtered out, in the paper's code or in ours.

### 2.3 What ran where, and when
| dates | where | what | chunks | GPU-h |
|---|---|---|---|---|
| 13 Oct night | roussette | 7B pair, AIME24, seeds 1–2 (first look at N=64) | 4 | 4 |
| 15–16 Oct, two nights | roussette, baudroie, labre, mulet | 7B pair AIME24 seeds 3–16 (to N=512); AMC23 seeds 1–4 (N=128); Math-7B pair AIME24 seeds 1–8 (N=256) | 28 + 8 + 16 | 26 + 5 + 8 |
| 16 Oct evening | roussette | add-on C (guessing floor), Fig. 6 perplexity | 4 + scoring | 1 |
| 17 Oct (Saturday, no curfew) | roussette | add-on D (distilled model + scoring); Math-7B pair seeds 9–16 (Fig. 11 to N=512) | 1 + 16 | 2 + 8 |

Totals: 77 chunks, about 73,000 graded reasoning responses plus 72,000 answer-only samples for the guessing floor,
roughly 55 GPU-hours. Measured time per chunk on an RTX 3090: 7B pair on AIME24 54 min (base) / 57 min (RL);
on AMC23 32 / 40 min; Math-7B pair 28–29 min (3,000-token cap); R1-Distill 105 min for one chunk.

Practicalities that shaped the schedule: the servers may only be used 18:30–07:30 on weekdays (weekends are free),
and a lab cleanup job kills all processes of logged-out users at 00:33 and 06:33 on weekdays. The work was split
over four servers: each ran its own job list (`runs/`), and the outputs were merged for the analysis. All analysis
scripts are short plain Python in `scripts/` and read the committed sample files directly, so every number below
can be regenerated from the repo.

---

## 3. Reproduced results

### 3.1 Fig. 2: pass@k, base vs RL (AIME24 at N=512, AMC23 at N=128)

![](results/aime24_passk_N512.png)

| AIME24, k | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 512 |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-7B (base) | 7.2% | 11.3% | 16.5% | 22.6% | 29.4% | 36.5% | 44.3% | 52.6% | 60.1% | **66.7%** |
| SimpleRL-Zoo (RL) | **15.6%** | 20.0% | 24.1% | 28.3% | 33.0% | 38.5% | 44.7% | 51.2% | 57.4% | 63.3% |

![](results/amc23_passk_N128.png)

| AMC23, k | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-7B (base) | 36.9% | 50.1% | 61.5% | 70.9% | 79.1% | 86.2% | 91.7% | **97.5%** |
| SimpleRL-Zoo (RL) | **55.8%** | 65.5% | 74.1% | 81.1% | 85.8% | 88.6% | 90.6% | 92.5% |

This is the paper's pattern, on both benchmarks. At k=1 the RL model is far ahead (more than double on AIME24,
+19 points on AMC23). The base curve is steeper, the two cross between k=64 and k=128 on AIME24 and between k=32 and
k=64 on AMC23, and at the largest k the base is ahead by 3.4 and 5 points. On AMC23 the base solves 39 of 40
problems at least once in 128 tries.

Chronologically, we saw this first with only N=64 (seeds 1–2, 13 October): the curves met exactly at k=64
(43.3% each). Going to N=512 confirmed that the base keeps pulling away rather than just touching the RL curve.

The paper used N=1024 on AIME24 and up to 1024 on AMC23; we used 512 and 128. The crossover points we see are in the
same range as the paper's (its Fig. 2 shows crossings between roughly k=32 and k=256 depending on the benchmark).

### 3.2 Fig. 5 / Table 2: which problems get solved

The pass@k curves say *how many* problems each model can solve; this says *which*. For every problem we count how
many of the N samples were correct.

![](results/aime24_overlap_N512.png)

| AIME24, N=512 | base | RL |
|---|---|---|
| pass@1 | 7.2% | 15.6% |
| problems solved at least once (of 30) | 20 | 19 |

| solved by | problems | detail |
|---|---|---|
| both | 17 | |
| base only | 3 | solved 55, 3 and 1 times out of 512 |
| RL only | 2 | each solved exactly once out of 512 |
| neither | 8 | |

| AMC23, N=128 | base | RL |
|---|---|---|
| pass@1 | 36.9% | 55.8% |
| problems solved at least once (of 40) | 39 | 37 |

| solved by | problems | detail |
|---|---|---|
| both | 36 | |
| base only | 3 | solved 1, 2 and 1 times out of 128 |
| RL only | 1 | solved 2 times out of 128 |
| neither | 0 | |

The RL model's solvable set is almost a subset of the base model's, as in the paper's Table 2. The one AIME24
problem the base solves 55 times out of 512 and the RL model never is the clearest case: RL did not just sharpen,
it lost a problem. The bar chart also shows the sharpening directly: on problems both solve, the RL model's bar is
usually higher (it solves them more reliably), while the base has more problems with a small but non-zero rate.

### 3.3 Fig. 6: perplexity of the RL model's answers under the base model

Idea: if RL only re-weights what the base already does, then the RL model's solutions should look like ordinary
base-model text. We measure that by *perplexity*: feed the base model the problem (with the same prompt) followed by
a response, and compute how surprised it is by the response, token by token (exp of the mean negative
log-likelihood; 1.0 means every token was the base's top prediction). We scored every seed-1 AIME24 response of
both models, 960 each, under the base Qwen2.5-7B (responses over 4,096 tokens, about 5%, skipped for GPU memory).

![](results/aime24_ppl_seed1.png)

| responses from | mean perplexity under Qwen2.5-7B | median |
|---|---|---|
| Qwen2.5-7B itself | 1.158 | 1.147 |
| SimpleRL-Zoo (RL) | **1.129** | **1.112** |

The RL model's responses are *more* likely under the base than the base's own samples. That is the paper's Fig. 6:
RL moves the model towards the most typical part of the base's own distribution. Nothing in the RL model's
reasoning is new to the base. (Compare this with add-on D in Section 4.4, where a distilled model gives the opposite
picture.)

### 3.4 Fig. 11: Qwen2.5-Math-7B vs Oat-Zero (not reproduced)

Same experiment as Fig. 2 for a math-specialised base and its RL version. Both models have a 4,096-token context,
so responses are capped at 3,000 tokens. We first ran N=256 (seeds 1–8, 15–16 October) and, since the curves had not
crossed, doubled to N=512 on 17 October.

![](results/aime24_math_passk_N512.png)

| AIME24, k | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 512 |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-Math-7B (base) | 13.0% | 20.8% | 28.8% | 35.4% | 41.4% | 47.7% | 54.0% | 60.3% | 66.0% | 70.0% |
| Oat-Zero (RL) | **30.1%** | 36.6% | 41.7% | 46.1% | 50.7% | 56.1% | 61.8% | 67.4% | 72.8% | **80.0%** |

| overlap, N=512 | |
|---|---|
| solved by both | 19 |
| base only | 2 (one of them 278 times out of 512, never by Oat-Zero; the other once) |
| RL only | 5 (18, 10, 6, 1 and 1 times out of 512) |
| neither | 4 |

Oat-Zero stays about 10 points ahead at every k from 32 on, and the gap at k=512 is the same as at k=256: doubling
N did not help the base. The RL-only problems it solves 18 and 10 times are not rare luck. At N=256 the picture was
the same (66.7% vs 76.7% at k=256).

Why our setting is harsher for this base than the paper's:
- **Token cap.** The paper reports 16,384 tokens for all evaluations; these models cannot go past 4,096, and we do
  not know how the authors handled that. With our 3,000-token cap, 12.3% of the base's responses are cut off and
  graded wrong, against 6.1% of Oat-Zero's. The base also returns an empty response 3.6% of the time (Oat-Zero: never).
- **Prompt.** We found afterwards that the paper evaluates this pair with the Oat prompt (the instruction in the
  system turn; the repo has it as template `qwen25-math-cot`), while we used the SimpleRL prompt for all pairs.
  A base model can be sensitive to this.
- **N.** 512 is still half the paper's 1,024.

Our other measurements on this pair behave like the 7B pair: majority vote plateaus (27% base vs 43% Oat-Zero at
k=512), answer entropy 4.2 vs 3.3 bits. We report Fig. 11 as **not reproduced at our budget and settings**. A rerun
with the Oat prompt and a 3,600-token cap (the real limit given the longest prompt) would cost about 16 GPU-hours.

---

## 4. Our additional experiments

A and B were done first (already at N=64), C on 16 October (the same evening as the Fig. 6 perplexity scoring),
D on 17 October. A planned fifth experiment (the crossover at smaller model sizes) was dropped.

### 4.1 Add-on A: majority voting and answer diversity

*Question.* pass@k rewards getting it right *once* in k tries. A user cannot pick the right answer out of k without
the ground truth, but they can take a majority vote (maj@k). Does the base model's large-k advantage survive voting?
And is RL's sharpening visible directly in how varied the final answers are?

*Method.* From the same samples: maj@k = accuracy of the most frequent final answer among k samples (averaged over
random subsets). Answer entropy = Shannon entropy, in bits, of the distribution of final answers over all N samples,
averaged over problems (0 bits = always the same answer).

![](results/aime24_addons_N512.png)
(left panel: pass@k vs maj@k; middle: add-on B; right: response-length histogram, see B)

| AIME24, N=512 | base | RL |
|---|---|---|
| maj@1 / maj@8 / maj@64 / maj@512 | 7.1% / 12.1% / 14.9% / 16.7% | 15.8% / 20.4% / 23.5% / 23.3% |
| answer entropy | 5.44 bits | 3.80 bits |

| AMC23, N=128 | base | RL |
|---|---|---|
| maj@1 / maj@8 / maj@64 / maj@128 | 36.4% / 51.4% / 57.6% / 57.5% | 55.4% / 61.8% / 62.7% / 62.5% |
| answer entropy | 3.08 bits | 1.52 bits |

*Result.* Majority voting saturates early for both models, at a level far below pass@k, and the RL model stays ahead
under voting at every k. The base's large-k advantage is coverage: the right answer is in there somewhere, but it is
not the most frequent one. Answer entropy shows the sharpening directly: the RL model spreads its answers over
roughly a third as many effective options (3.8 vs 5.4 bits is a factor 3 in "effective number of answers").
This supports the paper's reading (RL concentrates probability mass) and also qualifies the practical meaning of the
crossover: without an oracle verifier, you do not get the base's pass@512.

### 4.2 Add-on B: accuracy per generated token, and response lengths

*Question.* The RL model writes longer responses. Is the crossover an artefact of comparing at equal k rather than
equal compute?

*Method.* Count tokens in every response with the Qwen tokenizer; re-plot pass@k against k × mean response length
(middle panel above). Also plot the response-length histogram (right panel).

| mean response length | base | RL |
|---|---|---|
| AIME24 | 1,276 tokens | 1,499 tokens |
| AMC23 | 837 tokens | 1,056 tokens |

*Result.* Per generated token the base overtakes earlier (around 5×10⁴ tokens per problem instead of k≈90). The
crossover is not an artefact of the RL model being cheaper; it is slightly more expensive.

*A side finding.* The length histogram has a spike at about 8,000 tokens for both models: 5% of the base's and 3%
of the RL model's AIME24 responses are repetition loops that stop there without an answer. The evaluation code
reports them as normal stops (its "clip ratio" is 0.000), so the effective budget was about 8k tokens, not 16k.
This hits both models and does not change any conclusion, but it means "max 16,000 tokens" overstates what the
models used.

### 4.3 Add-on C: the guessing floor

*Question.* AIME answers are integers from 0 to 999, AMC23 answers are often small integers. With 512 tries, how
much pass@k would a model get by just guessing a number, no reasoning at all? If that is close to the reasoning
curves, the large-k numbers mean little. (The paper discusses this risk in words and checks CoTs by hand.)

*Method.* Same models, same problems, but the prompt is "Question: … Answer:" with a 16-token budget, so the model
can only emit a number. 512 samples per problem, graded by the same grader.

![](results/aime24_guess_floor.png)

![](results/amc23_guess_floor.png)

| pass@k of the 16-token guesser, k = | 1 | 32 | 128 | 512 |
|---|---|---|---|---|
| AIME24, base | 0.04% | 1.2% | 4.6% | 13.3% |
| AIME24, RL | 0.02% | 0.6% | 2.3% | 6.7% |
| AMC23, base | 1.6% | 15.6% | 23.8% | 37.5% |
| AMC23, RL | 0.7% | 8.5% | 13.5% | 20.0% |

*Result.* On AIME24 guessing gives 13% at k=512 against 67% with reasoning: guessing is a small part of the
large-k success and nowhere near the curves. On AMC23 guessing is not negligible (37.5% at k=512, with reasoning
reaching 97.5% at k=128), because the answer space is small; this is a reason to prefer AIME24 for large-k claims.
Interesting detail: the RL model is a *worse* guesser than the base on both benchmarks, again consistent with RL
narrowing the distribution.

### 4.4 Add-on D: distillation vs RL, seen through the base model

*Question.* The paper's closing argument (its Fig. 7) is that distillation, unlike RL, adds genuinely new
reasoning. Fig. 6 tested the RL half of that with perplexity. We test the distillation half the same way.

*Method.* DeepSeek-R1-Distill-Qwen-7B is Qwen2.5-Math-7B fine-tuned on DeepSeek-R1 reasoning traces, so it shares
its base with Oat-Zero. We sampled 32 AIME24 responses per problem from it (with its own chat prompt, added to the
repo as template `r1-distill`; 3,000-token cap because the scorer has a 4,096 context) and scored them under the
base Qwen2.5-Math-7B, next to the base's own and Oat-Zero's seed-1 responses, with `<think>` tags removed so only the
reasoning text is scored. The distilled model almost always hits the cap (910 of 960 responses are cut off), so its
accuracy here means nothing; only the perplexity does.

![](results/aime24_math_ppl_seed1.png)

| responses from | mean PPL under Qwen2.5-Math-7B | median | share with PPL > 1.5 |
|---|---|---|---|
| Qwen2.5-Math-7B itself (base) | 1.25 | 1.09 | 12% |
| Oat-Zero (RL on this base) | 1.10 | 1.10 | 0% |
| R1-Distill (distilled on this base) | **1.93** | **1.87** | **98%** |

*Result.* The two cases do not even overlap. The RL model's responses sit inside the base's bulk (again slightly
more typical than the base's own samples), while nearly every distilled response is text the base finds unlikely.
The base's *mean* is pulled up by its own junk tail (rambling and the 35 empty responses, which were skipped), which
is why the median is the fairer number. This is the picture the paper describes: RL sharpens the existing
distribution, distillation moves the model somewhere new. It is also the strongest result we added: it shows the
perplexity test can tell the two kinds of training apart.

---

## 5. What it adds up to

| experiment | paper says | we found | verdict |
|---|---|---|---|
| Fig. 2, AIME24 (7B) | base overtakes RL at large k | crosses at k≈64–128; base 66.7% vs 63.3% at k=512 | reproduced |
| Fig. 2, AMC23 (7B) | same | crosses at k≈32–64; base 97.5% vs 92.5% at k=128 | reproduced |
| Fig. 5 / Table 2 | RL's solvable set ⊂ base's | AIME24 3 base-only vs 2 RL-only (each 1/512); AMC23 3 vs 1 | reproduced |
| Fig. 6 | RL responses have low PPL under base | 1.13 (RL) vs 1.16 (base's own) | reproduced |
| Fig. 11, Math-7B vs Oat-Zero | base overtakes RL | RL still 10 points ahead at k=512 | **not reproduced** (cap, prompt, N) |
| A: maj@k, entropy | (discussed in words) | voting plateaus, RL stays ahead under voting; RL answers 3× less diverse | supports the paper; qualifies its practical meaning |
| B: pass@tokens | — | base overtakes earlier per token; ~8k repetition-loop ceiling in both models | supports the paper |
| C: guessing floor | (hand-checked CoTs) | 13% at k=512 on AIME24 vs 67% reasoning; 37.5% on AMC23 | large-k success is not guessing, AIME24 is the safer benchmark |
| D: distilled model PPL | distillation adds new reasoning (Fig. 7) | distilled responses PPL 1.87 vs 1.10 for RL under the same base, no overlap | supports the paper, new evidence |

The central claim holds in our hands for the pair the paper is built around, and the mechanism the paper proposes
(sharpening, not new capability) is visible from three independent angles: which problems get solved, how diverse
the answers are, and how the base model scores the RL model's text. The clearest counterexample to a naive reading
is our own Fig. 11 result: when the base is handicapped by a hard token cap, RL's advantage does not vanish at the k
we can afford. Whether that is a limit of
the claim or of our budget is exactly the question a follow-up should settle.

---

## 6. Deviations from the paper and known caveats

| item | paper | ours | effect |
|---|---|---|---|
| max response tokens, 7B pair | 16,384 | 16,000 | none (no response reached either; the real ceiling is the ~8k loops) |
| max response tokens, Math-7B pair and R1-Distill | 16,384 stated | 3,000 (4,096-token context; prompt up to 427 tokens, so 3,600 would have been possible) | penalises the Math-7B base (12% truncated vs 6%); main suspect for Fig. 11 |
| prompt, Math-7B pair | Oat prompt | SimpleRL prompt | unknown; second suspect for Fig. 11 |
| N on AIME24 | 1,024 | 512 (7B and Math-7B pairs) | crossover found anyway for 7B |
| N on AMC23 | up to 1,024 | 128 | fine (base already at 97.5%) |
| repetition loops | not discussed | ~5% / 3% of 7B responses stop at ~8k tokens without an answer | both models, no conclusion changes |
| perplexity scoring | — | responses > 4,096 tokens skipped (5% for the 7B pair) | small |
| truncated responses | graded as attempts | same (their code) | counts against whichever model is cut more |

---

## 7. Files
- `results/`: every figure in this report and the numbers behind it, named
  `<benchmark>[_math]_<analysis>_N<samples per problem>` (`_math` = the Qwen2.5-Math-7B / Oat-Zero pair). File types:
  `.png` figure, `.csv` pass@k table (rows = models, columns = k), `.md` overlap tables, `.txt` maj@k / entropy /
  length numbers, `.json` per-response negative log-likelihoods (perplexity = exp of them). Files at smaller N
  (AIME24 N=64 and N=288, Math-7B pair N=128 and N=256) are the earlier snapshots mentioned in Sections 3.1 and 3.4.
- `samples/<run>/eval_results/global_step_0/<bench>/*.jsonl`: every sampled response with its grade, one file per
  chunk (run names `<model>_<bench>_temp0.6_n32_seed<s>`).
- `scripts/`: `passk.py` (Fig. 2 / Fig. 11), `overlap.py` (Fig. 5), `addons.py` (A, B), `guess_floor.py` (C),
  `ppl.py` (Fig. 6; `ppl.py math` is D), `run_chunks.sh` (samples the chunks of a job list in `runs/`). The analysis
  scripts take the number of seeds, the benchmark and the model pair, e.g. `python scripts/passk.py 16 aime24`,
  `python scripts/passk.py 8 aime24 math`.
- `setup.sh`: fetches the authors' code and applies `EDITS.md`; `./setup.sh gpu` also builds the sampling environment.
- `slides/slides.html`: the slides of the talk (19 October 2026), a self-contained HTML deck.
