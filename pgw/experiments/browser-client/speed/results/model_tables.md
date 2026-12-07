
### 0.5B: per row and pass

| schedule | trips | MB up | MB down | page work per row, ms (1 thread) | mask making per slot, ms |
|---|---|---|---|---|---|
| standard (today) | 96 | 0.72 | 1.22 | 61 | 73 |
| fused2 (K56) | 49 | 1.27 | 2.13 | 59 | 146 |
| attention local | 48 | 0.55 | 1.02 | 63 | 64 |
| attention + down local | 24 | 0.09 | 0.93 | 84 | 43 |

### 0.5B: tokens/s (A)

| schedule | 20/100 RTT 5 | 20/100 RTT 20 | 20/100 RTT 50 | 100/100 RTT 5 | 100/100 RTT 20 | 100/100 RTT 50 | 1000/1000 RTT 5 | 1000/1000 RTT 20 | 1000/1000 RTT 50 |
|---|---|---|---|---|---|---|---|---|---|
| standard, 1 row | 1.04 | 0.42 | 0.19 | 1.38 | 0.46 | 0.20 | 1.71 | 0.49 | 0.20 |
| fused2, 1 row | 1.00 | 0.58 | 0.31 | 1.69 | 0.75 | 0.36 | 2.89 | 0.93 | 0.39 |
| fused2, R=3 head+lookup (tau 1.64) | 0.66 | 0.51 | 0.35 | 1.31 | 0.83 | 0.47 | 3.16 | 1.31 | 0.60 |
| attention local, 1 row | 1.61 | 0.75 | 0.36 | 2.26 | 0.86 | 0.38 | 3.03 | 0.95 | 0.40 |
| attention + down local, 1 row | 3.12 | 1.47 | 0.71 | 3.42 | 1.53 | 0.73 | 4.56 | 1.73 | 0.77 |
| attention + down local, R=2 head+lookup (tau 1.43) | 2.79 | 1.64 | 0.90 | 3.12 | 1.75 | 0.93 | 4.59 | 2.13 | 1.03 |
| attention + down local, R=3 head+lookup (tau 1.64) | 2.32 | 1.54 | 0.92 | 2.63 | 1.67 | 0.96 | 4.06 | 2.15 | 1.11 |
| attention + down local, R=4 lookup, extraction (tau 2.66) | 2.96 | 2.11 | 1.34 | 3.37 | 2.31 | 1.42 | 5.37 | 3.11 | 1.69 |
| attention + down local, R=4 head+lookup, extraction (tau 3.12) | 3.47 | 2.48 | 1.58 | 3.95 | 2.71 | 1.67 | 6.29 | 3.65 | 1.98 |

### 7B: per row and pass

| schedule | trips | MB up | MB down | page work per row, ms (1 thread) | mask making per slot, ms |
|---|---|---|---|---|---|
| standard (today) | 112 | 3.33 | 5.56 | 258 | 1332 |
| fused2 (K56) | 57 | 5.82 | 9.73 | 248 | 2663 |
| attention local | 56 | 2.52 | 4.64 | 418 | 1164 |
| attention + down local | 28 | 0.40 | 4.24 | 871 | 776 |

### 7B: tokens/s (A)

| schedule | 20/100 RTT 5 | 20/100 RTT 20 | 20/100 RTT 50 | 100/100 RTT 5 | 100/100 RTT 20 | 100/100 RTT 50 | 1000/1000 RTT 5 | 1000/1000 RTT 20 | 1000/1000 RTT 50 |
|---|---|---|---|---|---|---|---|---|---|
| standard, 1 row | 0.38 | 0.23 | 0.13 | 0.64 | 0.31 | 0.15 | 1.08 | 0.38 | 0.17 |
| fused2, 1 row | 0.27 | 0.22 | 0.16 | 0.56 | 0.38 | 0.23 | 1.48 | 0.65 | 0.31 |
| fused2, R=3 lookup only, chat (tau 1.20) | 0.12 | 0.11 | 0.09 | 0.25 | 0.21 | 0.16 | 0.85 | 0.53 | 0.30 |
| fused2, R=3 head+lookup, chat (tau 1.64) | 0.16 | 0.15 | 0.13 | 0.34 | 0.29 | 0.22 | 1.16 | 0.72 | 0.41 |
| fused2, R=5, 4 tokens per pass (needs a draft model) | 0.23 | 0.22 | 0.20 | 0.52 | 0.46 | 0.39 | 1.85 | 1.32 | 0.85 |
| attention local, 1 row | 0.48 | 0.34 | 0.22 | 0.78 | 0.47 | 0.26 | 1.29 | 0.62 | 0.30 |
| attention + down local, 1 row | 0.66 | 0.52 | 0.36 | 0.72 | 0.55 | 0.38 | 0.95 | 0.68 | 0.43 |
| attention + down local, R=3 lookup only, chat (tau 1.20) | 0.28 | 0.26 | 0.22 | 0.31 | 0.28 | 0.23 | 0.42 | 0.36 | 0.29 |
| attention + down local, R=3 head+lookup, chat (tau 1.64) | 0.38 | 0.35 | 0.30 | 0.42 | 0.38 | 0.32 | 0.57 | 0.50 | 0.40 |
| attention + down local, R=5, 4 tokens per pass (needs a draft model) | 0.57 | 0.54 | 0.48 | 0.63 | 0.59 | 0.52 | 0.85 | 0.78 | 0.67 |

The same with the page's work on 4 wasm threads (page work / 4; needs a threaded core):

| schedule | 20/100 RTT 5 | 20/100 RTT 20 | 20/100 RTT 50 | 100/100 RTT 5 | 100/100 RTT 20 | 100/100 RTT 50 | 1000/1000 RTT 5 | 1000/1000 RTT 20 | 1000/1000 RTT 50 |
|---|---|---|---|---|---|---|---|---|---|
| standard, 1 row | 0.41 | 0.24 | 0.13 | 0.73 | 0.33 | 0.16 | 1.37 | 0.42 | 0.17 |
| fused2, 1 row | 0.29 | 0.23 | 0.17 | 0.62 | 0.41 | 0.24 | 2.05 | 0.74 | 0.33 |
| fused2, R=3 lookup only, chat (tau 1.20) | 0.12 | 0.11 | 0.10 | 0.28 | 0.24 | 0.18 | 1.39 | 0.70 | 0.35 |
| fused2, R=3 head+lookup, chat (tau 1.64) | 0.17 | 0.15 | 0.13 | 0.39 | 0.32 | 0.24 | 1.90 | 0.96 | 0.48 |
| fused2, R=5, 4 tokens per pass (needs a draft model) | 0.25 | 0.24 | 0.21 | 0.59 | 0.52 | 0.43 | 3.24 | 1.91 | 1.05 |
| attention local, 1 row | 0.56 | 0.38 | 0.23 | 1.03 | 0.55 | 0.29 | 2.18 | 0.77 | 0.34 |
| attention + down local, 1 row | 1.15 | 0.78 | 0.47 | 1.36 | 0.86 | 0.50 | 2.48 | 1.21 | 0.60 |
| attention + down local, R=3 lookup only, chat (tau 1.20) | 0.52 | 0.44 | 0.34 | 0.63 | 0.51 | 0.38 | 1.31 | 0.90 | 0.55 |
| attention + down local, R=3 head+lookup, chat (tau 1.64) | 0.71 | 0.60 | 0.46 | 0.86 | 0.70 | 0.52 | 1.80 | 1.23 | 0.75 |
| attention + down local, R=5, 4 tokens per pass (needs a draft model) | 1.07 | 0.96 | 0.80 | 1.29 | 1.14 | 0.92 | 2.81 | 2.17 | 1.49 |
