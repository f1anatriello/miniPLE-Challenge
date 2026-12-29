# Kaggle notebooks

All proxy experiments ran on Kaggle with the challenge code at commit `9d61d15` (torch 2.11.0+cu130). The proxy is a 10 × 384 MiniPLE (ple_dim 32, 41.1M parameters) trained on 843M tokens with fp16 and the baseline recipe; each GPU session had 2 × T4 and trained one run per GPU. Results are reported as differences from the control C (10 × 384, linear cooldown), paired per sequence with 95% bootstrap intervals.

Files are numbered in the order the experiments were run. The *Kaggle name* column gives the original notebook name on Kaggle; the outputs still refer to it in their input paths (for example `/kaggle/input/notebooks/<account>/sciocco-tentativo-1/`).

## Data and baseline check

| File | Kaggle name | What we did |
|---|---|---|
| `00_data_sha256_check` | `sha256check` | Rebuilt the 3B training data with `prepare_data.py` (CPU only) and checked it byte for byte against the baseline manifest: all 4 training files match, so the supplied baseline is a valid control. |

## Learning-rate schedule (cooldown study)

| File | Kaggle name | What we did |
|---|---|---|
| `01_cooldown_A_control` | `sciocco-tentativo-1` | Session A: prepared the proxy data and trained the control C with the baseline linear cooldown on seeds 1337 and 1338 (CE 3.5144 and 3.5121). Its checkpoints are the starting point of all later proxy sessions. |
| `02_cooldown_B_shapes` | `sciocco-tentativo-1b` | Session B: restarted from the end of the stable phase of A and compared (1 − x)² and 1 − √x cooldowns with a repeated linear one, on both seeds. Both non-linear shapes ended worse (+0.008 and +0.0045 nats). |
| `03_cooldown_N_lr_floor` | `floor-experimenta` | Session N: same restart, with a learning-rate floor at 10% of the peak on the Muon group, the AdamW group or both. All changes stayed within 0.0013 nats of the linear cooldown. |

## Model shape and PLE

| File | Kaggle name | What we did |
|---|---|---|
| `04_depth_width_pilot` | `depth-width` | Pilot by A. Unmüßig: trained a deeper (18 × 320) and a wider (6 × 448) proxy at a similar parameter count, seed 1337. The deeper one improved (3.4924), the wider one got worse (3.5908) than the control (3.5144). |
| `05_ple_zeroing_diagnosis` | `diagnosiple` | No training: set the static PLE table to zero in trained checkpoints (proxy, both seeds, and the supplied 3B baseline). The CE rose by only 0.014 nats on the proxy and 0.028 on the baseline: the table is largely underused. |
| `06_R_reallocation_vs_gemma_scaling` | `ple-test` | Session R: trained R (14 layers, ple_dim 8, parameters moved from the PLE table to depth) and pleG (static table scaled by √ple_dim, as in Gemma). R gained 0.055 nats over C, pleG only 0.009. |
| `07_F_depth_vs_reallocation` | `notebook-fidass` | Session F: trained D (14 layers, ple_dim 23, narrower MLP) and W (10 layers, ple_dim 8, wider MLP) to separate depth from the reallocation of parameters (D −0.017, W −0.027 nats). |
| `08_checkpoint_analysis` | `analisi-depth-alloc` | No training: analysed the checkpoints of C, D, W, R and pleG (skipping one block at a time, zeroing the PLE table, paired differences). It quantified depth vs reallocation (R − W −0.027, R − D −0.038) and their interaction (−0.010). |
| `09_S1_ple4_depth12` | `ple4depth12` | Session S1: trained R with ple_dim 4 and R with 12 layers. ple_dim 4 gave no measurable gain over 8 (−0.001), and 12 layers were worse than 14 (+0.006), confirming the R shape. |
| `10_S2_second_seed` | `r-wseed2` | Session S2: repeated R and W with seed 1338. The ordering R < W < C held (R −0.050, W −0.026); seed-to-seed noise was 0.001–0.0025 nats. |

## Final models

| File | Kaggle name | What we did |
|---|---|---|
| `11_demo_samples` | `demo-samples` | CPU only: generated text from the baseline, R-like and W-like checkpoints for 4 fixed prompts (greedy, 64 new tokens, seed 1337), including the failure case shown in the demo. |

## Source versions (no outputs)

These are the versions we edited before running, in `source_versions/`; the executed copies above hold the results.

| File | Original name | Executed as |
|---|---|---|
| `src_01_02_cooldown_A_B` | `miniple_cooldown_rami` | `01_cooldown_A_control` and `02_cooldown_B_shapes` (the same notebook detects which session to run) |
| `src_03_cooldown_N` | `miniple_cooldown_N` | `03_cooldown_N_lr_floor` |
| `src_05_ple_zeroing_diagnosis` | `miniple_ple_diagnosi` | `05_ple_zeroing_diagnosis` |
| `src_08_checkpoint_analysis` | `miniple_analisi_checkpoint` | `08_checkpoint_analysis` |
| `src_cooldown_plots_not_run` | `miniple_cooldown_analisi` | not run (CPU plots of sessions A and B) |

The full-scale runs (R-like, W-like, noPLE) were trained on a rented RTX 3090 (RunPod), not on Kaggle; see the run logs and the ledger.
