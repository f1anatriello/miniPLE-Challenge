# Experiment ledger

All attempted runs, including pilots and failed attempts, with their compute cost. RTX 3090 runs were rented on
RunPod at about 0.52 $/h. Rows marked TBD are still being collected from the team.

## Pilots on the 41M proxy (Kaggle T4, free)

Proxy: 10 layers × 384, ple_dim 32, 41.1M parameters, 842,629,120 tokens (20.5 tokens per parameter), same
schedule shape as the 3B run. Proxy numbers are only compared with each other, never with the official ones.

| # | Experiment | Variant | Seed | Final CE | Outcome | GPU-h |
|---|---|---|---:|---:|---|---:|
| P1 | Cooldown shape | linear (control) | 1337 | 3.5139 | reference | TBD |
| P2 | Cooldown shape | 1 − x² (launched by mistake instead of (1 − x)²) | 1337 | 3.5161 | discarded, wrong shape | TBD |
| P3 | Cooldown shape | 1 − √x | 1337 | 3.5186 | worse than linear | TBD |
| P4 | Cooldown shape | linear (control) | 1338 | 3.5112 | seed noise 0.0027 | TBD |
| P5 | Cooldown shape | 1 − √x and (1 − x)² branched from one checkpoint, LR floor side test | 1337, 1338 | see slides | both shapes worse than linear (+0.0045, +0.008) on both seeds: negative result, direction abandoned | TBD |
| P6 | Depth/width at fixed PLE share (Annika, `proxy/depth_width_annika.ipynb`) | deep 18 × 320 vs wide 6 × 448, both ~41M parameters with a 26% PLE share, control 10 × 384 from P1 | 1337 | deep 3.4924, wide 3.5908 | deep better than the control (−0.022), wide clearly worse (+0.077): depth is the more promising direction | 0.85 (this notebook version) |
| P7 | PLE reallocation (Ivan) | control, R (14 layers, ple_dim 8), W (wider MLP), D (depth only) | 1337, 1338 | see slides | R − control −0.055 / −0.050, W − control −0.027 / −0.026: chosen for the full runs | TBD |

## Checks before the full runs (local RTX 4060, Tars, no cost)

| # | What | Outcome |
|---|---|---|
| L1 | Integrity test (`setup/prova_integrita.sh`): environment, official checks and unit tests, patch, memory and speed of baseline / R-like / W-like, evaluation of the official checkpoint | passed, official checkpoint CE ≈ 3.0082 (`setup/bench_4060/`) |
| L2 | Extra gradient-checkpointing memory runs at micro-batch 8–20 (`setup/prova_gc_extra.sh`) | showed that W-like without checkpointing is at the 24 GB limit |

## Full runs (RTX 3090, RunPod, exact budget 2,999,910,400 tokens)

| # | Run | Dates (UTC) | Outcome | GPU-h | Cost |
|---|---|---|---|---:|---:|
| F1 | R-like, seed 1337 | 2026-12-07 19:28 → 12-08 13:21 | CE 2.9652, success criterion met | 17.9 | ~9.3 $ |
| F2 | W-like, seed 1337 | 2026-12-08 13:38 → 12-09 06:41 | CE 2.9798 | 17.0 | ~8.9 $ |
| F3 | R-like, seed 1338 (`training/coda_R_seed.sh`) | prepared 2026-12-09 | never started: the 3090 stayed unavailable and the remaining credit was too low; pod terminated on 2026-12-10 | 0 | storage only (~0.02 $/h while stopped) |
| F4 | noPLE, seed 1337 | 2026-12-26 11:28 → 12-27 01:15, benchmarks 12-27 21:20 → 21:44 | CE 2.9680 | 14.2 (+0.5–0.7 setup) | ~7.4–7.8 $ |
| F4a | noPLE benchmarks, first attempt | 2026-12-27 | failed: the fresh environment installed `tokenizers` 1.0.1, which removed `Tokenizer.get_vocab_size`; rerun after pinning `tokenizers==0.23.2` (training untouched) | included in F4 | included in F4 |

## Total compute

| | GPU-h | Cost |
|---|---:|---:|
| RTX 3090 (F1–F4) | about 49–50 | about 26 $ |
| Kaggle T4 pilots | TBD | 0 $ |
| RTX 4060 checks | local | 0 $ |
