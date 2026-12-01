# Fig. 5 / Table 2: per-problem solve counts and solvable-set overlap, base vs RL, from the saved chunks.
# usage: python scripts/overlap.py <seeds> [aime24|amc23] [7b|math]
import sys, json, collections
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

seed_max = int(sys.argv[1]) if len(sys.argv) > 1 else 2
bench = sys.argv[2] if len(sys.argv) > 2 else "aime24"
pair = sys.argv[3] if len(sys.argv) > 3 else "7b"
PAIRS = {"7b": {"Qwen2.5-7B": "base", "Qwen-2.5-7B-SimpleRL-Zoo": "SimpleRL-Zoo (RL)"},
         "math": {"Qwen2.5-Math-7B": "base", "Qwen2.5-Math-7B-Oat-Zero": "Oat-Zero (RL)"}}
models = PAIRS[pair]
tag = bench if pair == "7b" else f"{bench}_{pair}"
ckpt = "samples"
N = 32 * seed_max

def solved_counts(m):   # problem idx -> number of correct samples out of N
    c = collections.Counter()
    for s in range(1, seed_max + 1):
        for line in open(f"{ckpt}/{m}_{bench}_temp0.6_n32_seed{s}/eval_results/global_step_0/{bench}/test_qwen-boxed_-1_seed{s}_t0.6_s0_e-1.jsonl"):
            r = json.loads(line); c[r["idx"]] += sum(r["score"])
    return c

(mb, lb), (mr, lr) = models.items()
cb, cr = solved_counts(mb), solved_counts(mr)
idx = sorted(cb)
Sb, Sr = {i for i in idx if cb[i]}, {i for i in idx if cr[i]}
out = [f"# {bench}, {mb} vs {mr}, N={N} samples/problem, {len(idx)} problems", "",
       "| model | pass@1 | problems solved at least once (pass@N) |", "|---|---|---|",
       f"| {lb} | {np.mean([cb[i]/N for i in idx]):.3f} | {len(Sb)} |",
       f"| {lr} | {np.mean([cr[i]/N for i in idx]):.3f} | {len(Sr)} |", "",
       "| solved by | problems |", "|---|---|",
       f"| both | {len(Sb & Sr)} |", f"| base only | {len(Sb - Sr)} |", f"| RL only | {len(Sr - Sb)} |",
       f"| neither | {len(idx) - len(Sb | Sr)} |", "",
       "RL-only problems (idx: base count / RL count): " + ", ".join(f"{i}: {cb[i]}/{cr[i]}" for i in sorted(Sr - Sb)),
       "base-only problems: " + ", ".join(f"{i}: {cb[i]}/{cr[i]}" for i in sorted(Sb - Sr)), ""]
open(f"results/{tag}_overlap_N{N}.md", "w").write("\n".join(out)); print("\n".join(out))

order = sorted(idx, key=lambda i: (cb[i], cr[i]))   # Fig. 5 style: per-problem solve rate, sorted by the base
x = np.arange(len(order)); w = 0.4
plt.figure(figsize=(12, 4))
plt.bar(x - w/2, [cb[i]/N for i in order], w, label=lb); plt.bar(x + w/2, [cr[i]/N for i in order], w, label=lr)
plt.yscale("symlog", linthresh=1/N); plt.xticks(x, order, fontsize=7); plt.xlabel("problem idx (sorted by base solve rate)")
plt.ylabel(f"fraction of {N} samples correct"); plt.title(f"{bench}: per-problem solve rate, base vs RL"); plt.legend(); plt.grid(alpha=.3, axis="y")
plt.savefig(f"results/{tag}_overlap_N{N}.png", dpi=150, bbox_inches="tight")
