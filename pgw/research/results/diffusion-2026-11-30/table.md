| setting | acc | n | passes | trips | mask rows | net @0.5ms | net @5ms | net @26ms | wall s (plaintext 2xT4) | notes |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-7B AR greedy [all] | 95% | 20 | 350 | 19924 | 454 | 9.96 s | 99.62 s | 518.03 s | 22.8 | T=349 P=105 |
|   same, fast variant 49/pass [all] | 95% | 20 | 350 | 17128 | 454 | 8.56 s | 85.64 s | 445.33 s | 22.8 |  |
|   AR + spec 3.5 tok/pass [all] | 95% | 20 | 101 | 5733 | 603 | 2.87 s | 28.67 s | 149.07 s |  | rows assume k=4 verify width; draft cost not counted |
|   AR + spec, fast variant [all] | 95% | 20 | 101 | 4929 | 603 | 2.46 s | 24.64 s | 128.15 s |  |  |
| Dream-7B steps=32 (gen 256) | 5% | 20 | 32 | 1824 | 11243 | 0.91 s | 9.12 s | 47.42 s | 8.6 | rows/pass=351 (prompt 95 + 256), content tok=246 |
|   same, fast variant 49/pass | 5% | 20 | 32 | 1568 | 11243 | 0.78 s | 7.84 s | 40.77 s | 8.6 |  |
|   hypothetical prompt-cached | 5% | 20 | 33 | 1881 | 8287 | 0.94 s | 9.40 s | 48.91 s | 8.6 | not in official code |
| Dream-7B steps=64 (gen 256) | 25% | 20 | 64 | 3648 | 22486 | 1.82 s | 18.24 s | 94.85 s | 18.1 | rows/pass=351 (prompt 95 + 256), content tok=209 |
|   same, fast variant 49/pass | 25% | 20 | 64 | 3136 | 22486 | 1.57 s | 15.68 s | 81.54 s | 18.1 |  |
|   hypothetical prompt-cached | 25% | 20 | 65 | 3705 | 16479 | 1.85 s | 18.52 s | 96.33 s | 18.1 | not in official code |
| Dream-7B steps=128 (gen 256) | 55% | 20 | 128 | 7296 | 44973 | 3.65 s | 36.48 s | 189.70 s | 42.7 | rows/pass=351 (prompt 95 + 256), content tok=184 |
|   same, fast variant 49/pass | 55% | 20 | 128 | 6272 | 44973 | 3.14 s | 31.36 s | 163.07 s | 42.7 |  |
|   hypothetical prompt-cached | 55% | 20 | 129 | 7353 | 32863 | 3.68 s | 36.77 s | 191.18 s | 42.7 | not in official code |
| Dream-7B steps=256 (gen 256) | 80% | 20 | 256 | 14592 | 89946 | 7.30 s | 72.96 s | 379.39 s | 82.3 | rows/pass=351 (prompt 95 + 256), content tok=193 |
|   same, fast variant 49/pass | 80% | 20 | 256 | 12544 | 89946 | 6.27 s | 62.72 s | 326.14 s | 82.3 |  |
|   hypothetical prompt-cached | 80% | 20 | 257 | 14649 | 65631 | 7.32 s | 73.25 s | 380.87 s | 82.3 | not in official code |

per-question correct on dream subset:
qwen 19 / 20
dream 32 1 / 20
dream 64 5 / 20
dream 128 11 / 20
dream 256 16 / 20
meta {'n_q_requested': 20, 'gen_len': 256, 'steps': [32, 64, 128, 256], 'qwen_max_new': 768, 'dtype': 'float16', 'gpus': ['Tesla T4', 'Tesla T4'], 'elapsed_s': 1603.0935714244843, 'qwen_done_s': 624.7040929794312, 'dream_settings_done': [128], 'done': True, 'note': 'merged from kernels pgw-diffusion-vs-ar v2 (Qwen cap256, Dream 32/64), pgw-diffusion-qwen768 (Qwen cap768, Dream 128), pgw-diffusion-steps256 (Dream 256)'}
