# Job lists

Every chunk in `samples/` was produced from one line of these files by `scripts/run_chunks.sh <file>`
(line format: `<model> <benchmark> <seed> <max_tokens> [template] [n_sampling]`). Between them they list all 77 chunks.

The work was spread over four lab servers with one RTX 3090 each, which could only be used at night on weekdays.
Each server worked through its own list and the outputs were merged afterwards; the file names record which
machine ran what.

| file | server | when | chunks |
|---|---|---|---|
| `night1.txt` | roussette | 13 Oct 2026 | AIME24 seeds 1–2, Qwen2.5-7B and SimpleRL-Zoo |
| `roussette.txt` | roussette | 15–16 Oct | AIME24 seeds 3–6, same pair |
| `baudroie.txt` | baudroie | 15–16 Oct | AIME24 seeds 7–11, same pair |
| `labre.txt` | labre | 15–16 Oct | AIME24 seeds 12–16, same pair |
| `mulet.txt` | mulet | 15–16 Oct | AMC23 seeds 1–4, same pair; AIME24 seeds 1–8, Qwen2.5-Math-7B and Oat-Zero |
| `guess_floor.txt` | roussette | 16 Oct | add-on C: answer-only prompt, 16 tokens, 512 samples per problem |
| `weekend.txt` | roussette | 17 Oct | add-on D: DeepSeek-R1-Distill-Qwen-7B; AIME24 seeds 9–16, Qwen2.5-Math-7B and Oat-Zero |
