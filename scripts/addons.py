# Add-ons A and B from the saved samples (no GPU). usage: python scripts/addons.py <seeds> [aime24|amc23] [7b|math]
#  A. maj@k and final-answer entropy next to pass@k   B. pass@k re-plotted against generated tokens.
import sys, json, glob, random, collections, math
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformers import AutoTokenizer

seed_max = int(sys.argv[1]) if len(sys.argv) > 1 else 2
bench = sys.argv[2] if len(sys.argv) > 2 else "aime24"
pair = sys.argv[3] if len(sys.argv) > 3 else "7b"
PAIRS = {"7b": {"Qwen2.5-7B": "base", "Qwen-2.5-7B-SimpleRL-Zoo": "SimpleRL-Zoo (RL)"},
         "math": {"Qwen2.5-Math-7B": "base", "Qwen2.5-Math-7B-Oat-Zero": "Oat-Zero (RL)"}}
models = PAIRS[pair]
tag = bench if pair == "7b" else f"{bench}_{pair}"
ckpt = "samples"
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B")   # same tokenizer for all four Qwen2.5 models (tokenizer files only, ~10 MB)
N = 32 * seed_max
ks = [k for k in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024] if k <= N]
random.seed(0)

def pass_at_k(n, c, k):
    return 1.0 if n - c < k else 1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1))

def maj_at_k(preds, scores, k, draws=300):   # plurality vote on the pred string, ties -> first seen
    hit = 0
    for _ in range(draws):
        idx = random.sample(range(len(preds)), k)
        top = collections.Counter(preds[i] for i in idx).most_common(1)[0][0]
        hit += any(scores[i] for i in idx if preds[i] == top)
    return hit / draws

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
out = []
for m, label in models.items():
    probs = collections.defaultdict(lambda: {"pred": [], "score": [], "ntok": []})
    for s in range(1, seed_max + 1):
        f = f"{ckpt}/{m}_{bench}_temp0.6_n32_seed{s}/eval_results/global_step_0/{bench}/test_qwen-boxed_-1_seed{s}_t0.6_s0_e-1.jsonl"
        for line in open(f):
            r = json.loads(line); p = probs[r["idx"]]
            p["pred"] += r["pred"]; p["score"] += r["score"]
            p["ntok"] += [len(tok(c).input_ids) for c in r["code"]]
    P = list(probs.values())
    passk = [np.mean([pass_at_k(N, sum(p["score"]), k) for p in P]) for k in ks]
    majk = [np.mean([maj_at_k(p["pred"], p["score"], k) for p in P]) for k in ks]
    ent = np.mean([-sum(c / N * math.log2(c / N) for c in collections.Counter(p["pred"]).values()) for p in P])
    mean_tok = np.mean([t for p in P for t in p["ntok"]])
    ax[0].plot(ks, passk, "o-", label=f"{label} pass@k"); ax[0].plot(ks, majk, "s--", label=f"{label} maj@k")
    ax[1].plot([k * mean_tok for k in ks], passk, "o-", label=label)
    ax[2].hist([t for p in P for t in p["ntok"]], bins=40, alpha=.5, label=label)
    out.append(f"{label}: answer entropy {ent:.2f} bits/problem, mean {mean_tok:.0f} tokens/sample, "
               + " ".join(f"maj@{k}={v:.3f}" for k, v in zip(ks, majk)))
for a in ax[:2]: a.set_xscale("log"); a.grid(alpha=.3); a.legend(fontsize=8)
ax[0].set_xlabel("k"); ax[0].set_ylabel("accuracy"); ax[0].set_title(f"pass@k vs maj@k ({bench}, N={N})")
ax[1].set_xlabel("generated tokens per problem (k × mean length)"); ax[1].set_ylabel("pass@k"); ax[1].set_title("pass@tokens")
ax[2].set_xlabel("tokens per response"); ax[2].set_title("response length"); ax[2].legend()
plt.savefig(f"results/{tag}_addons_N{N}.png", dpi=150, bbox_inches="tight")
open(f"results/{tag}_addons_N{N}.txt", "w").write("\n".join(out) + "\n"); print("\n".join(out))
