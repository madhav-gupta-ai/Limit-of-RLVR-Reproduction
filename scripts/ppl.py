# Add-on E (Fig. 6): perplexity of the saved AIME24 responses (seed 1) under the base model.
# python scripts/ppl.py [7b|math]: 7b = Qwen2.5-7B vs SimpleRL-Zoo scored under Qwen2.5-7B (default);
# math = Qwen2.5-Math-7B vs Oat-Zero vs DeepSeek-R1-Distill-Qwen-7B (add-on F) scored under Qwen2.5-Math-7B.
# Prompt = the repo's qwen-boxed template, exactly as construct_prompt builds it with zero demos.
import sys, json, math
import numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForCausalLM
sys.path.insert(0, "limit-of-RLVR/math/examples/math_eval")
from utils import PROMPT_TEMPLATES
tmpl = PROMPT_TEMPLATES["qwen-boxed"][0]
ckpt = "samples"
pair = sys.argv[1] if len(sys.argv) > 1 else "7b"
PAIRS = {"7b": ("Qwen2.5-7B", {"Qwen2.5-7B": "base", "Qwen-2.5-7B-SimpleRL-Zoo": "SimpleRL-Zoo (RL)"}),
         "math": ("Qwen2.5-Math-7B", {"Qwen2.5-Math-7B": "base", "Qwen2.5-Math-7B-Oat-Zero": "Oat-Zero (RL)",
                                      "DeepSeek-R1-Distill-Qwen-7B": "R1-Distill (distilled)"})}
scorer, models = PAIRS[pair]
tag = "aime24" if pair == "7b" else f"aime24_{pair}"
MAXLEN = 4096  # responses longer than this are skipped (full-vocab logits in float for 16k tokens ~10 GB); raise or chunk if many are skipped

tok = AutoTokenizer.from_pretrained(f"models/{scorer}")
model = AutoModelForCausalLM.from_pretrained(f"models/{scorer}", torch_dtype=torch.bfloat16, device_map="cuda").eval()
res = {}
for m, label in models.items():
    nll, skipped = [], 0
    run, t = (f"{m}_aime24_r1-distill3000_temp0.6_n32_seed1", "r1-distill") if "Distill" in m else (f"{m}_aime24_temp0.6_n32_seed1", "qwen-boxed")
    for line in open(f"{ckpt}/{run}/eval_results/global_step_0/aime24/test_{t}_-1_seed1_t0.6_s0_e-1.jsonl"):
        r = json.loads(line)
        p = tok(tmpl.format(input=r["question"])).input_ids
        for c in r["code"]:
            c = c.replace("<think>", "").replace("</think>", "")   # distilled responses: score the reasoning text, not the tag tokens
            y = tok(c, add_special_tokens=False).input_ids
            if not y or len(y) > MAXLEN: skipped += 1; continue
            x = torch.tensor([p + y], device="cuda")
            with torch.no_grad():
                logits = model(x).logits[0, len(p) - 1:-1].float()
            nll.append(torch.nn.functional.cross_entropy(logits, x[0, len(p):]).item())
    res[label] = nll
    print(f"{label}: {len(nll)} responses, {skipped} skipped, mean NLL {np.mean(nll):.3f}, PPL {math.exp(np.mean(nll)):.3f}, median PPL {math.exp(np.median(nll)):.3f}")
json.dump(res, open(f"results/{tag}_ppl_seed1.json", "w"))
for label, nll in res.items(): plt.hist(np.exp(nll), bins=40, range=(1, 1.6) if pair == "7b" else (1, 3), alpha=.5, label=label)
plt.xlabel(f"PPL of response under {scorer} (base)"); plt.ylabel("responses"); plt.legend(); plt.title("AIME24, seed 1, 32 samples/problem")
plt.savefig(f"results/{tag}_ppl_seed1.png", dpi=150, bbox_inches="tight")
