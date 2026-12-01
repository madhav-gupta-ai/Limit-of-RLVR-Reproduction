# aime24, Qwen2.5-Math-7B vs Qwen2.5-Math-7B-Oat-Zero, N=512 samples/problem, 30 problems

| model | pass@1 | problems solved at least once (pass@N) |
|---|---|---|
| base | 0.130 | 21 |
| Oat-Zero (RL) | 0.301 | 24 |

| solved by | problems |
|---|---|
| both | 19 |
| base only | 2 |
| RL only | 5 |
| neither | 4 |

RL-only problems (idx: base count / RL count): 6: 0/18, 10: 0/10, 11: 0/1, 13: 0/1, 29: 0/6
base-only problems: 14: 1/0, 20: 278/0
