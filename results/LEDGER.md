# Experiment ledger

All attempted runs, including pilots and failed attempts, with their compute cost. RTX 3090 runs were rented on
RunPod at about 0.52 $/h.

## Pilots on the 41M proxy (Kaggle, free)

Proxy: 10 layers × 384, ple_dim 32, 41.1M parameters, 842,629,120 tokens (20.5 tokens per parameter), same
recipe and schedule shape as the 3B run, fp16. Each GPU session had 2 × T4 and trained one run per GPU. Proxy
numbers are only compared with each other, never with the official ones. Details and notebooks: `proxy/`
(`proxy/README_proxy.md`). Session hours are the wall-clock duration recorded in each executed notebook.

| # | Notebook | Experiment | Seeds | Outcome | Session h |
|---|---|---|---|---|---:|
| P0 | `00_data_sha256_check` | Rebuild the 3B training data (CPU) and check it against the baseline manifest | – | all 4 training files match: the supplied baseline is a valid control | 2.06 (CPU) |
| P1 | `01_cooldown_A_control` | Control C, linear cooldown | 1337, 1338 | CE 3.5144 / 3.5121 | 7.84 |
| P2 | `02_cooldown_B_shapes` | (1 − x)² and 1 − √x cooldowns vs a repeated linear one, from the end of the stable phase of P1 | 1337, 1338 | both shapes worse (+0.008, +0.0045): negative result, direction abandoned | 8.90 |
| P3 | `03_cooldown_N_lr_floor` | LR floor at 10% of the peak on Muon, AdamW or both | 1337, 1338 | all within 0.0013 of linear: no gain | 11.42 |
| P4 | `04_depth_width_pilot` | Deeper (18 × 320) and wider (6 × 448) proxy at similar parameter count | 1337 | deep 3.4924 (better), wide 3.5908 (worse) than C | 0.85 (last resumed version) |
| P5 | `05_ple_zeroing_diagnosis` | Zero the static PLE table in trained checkpoints (no training) | – | CE +0.014 (proxy), +0.028 (3B baseline): table largely underused | 0.19 |
| P6 | `06_R_reallocation_vs_gemma_scaling` | R (14 layers, ple_dim 8) and pleG (Gemma-style √ple_dim scaling) | 1337 | R −0.055, pleG −0.009 vs C | 10.54 |
| P7 | `07_F_depth_vs_reallocation` | D (14 layers, ple_dim 23, narrower MLP) and W (10 layers, ple_dim 8, wider MLP) | 1337 | D −0.017, W −0.027 vs C | 10.37 |
| P8 | `08_checkpoint_analysis` | Block skipping, PLE zeroing, paired differences on C, D, W, R, pleG (no training) | – | R − W −0.027, R − D −0.038, interaction −0.010 | 0.44 |
| P9 | `09_S1_ple4_depth12` | R with ple_dim 4, R with 12 layers | 1337 | ple_dim 4 no gain (−0.001), 12 layers worse (+0.006): R shape confirmed | 11.43 |
| P10 | `10_S2_second_seed` | R and W repeated | 1338 | R −0.050, W −0.026: ordering R < W < C holds, seed noise 0.001–0.0025 | 10.26 |
| P11 | `11_demo_samples` | Text samples from baseline, R-like, W-like (4 fixed prompts, greedy) | 1337 | used for the demo, includes a failure case | 0.15 (CPU) |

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
| Kaggle pilots (P0–P11) | 74.5 session hours, of which 71.6 on 2 × T4 (P1–P4, P6, P7, P9, P10): ≈144 T4 GPU-hours, plus earlier versions of P4 not recorded (about 150 in total) | 0 $ |
| RTX 4060 checks | local | 0 $ |
