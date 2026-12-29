# Experiment proposal

Written on 7 December 2026, before the full-scale runs, following `templates/PROPOSAL.md` of the challenge repository.
The section *Changes to the plan* at the end records what changed afterwards and why.

- **Team:** Fantastic Four (Annika Unmüßig, Francesco Anatriello, Valentina Foschi, Ivan Dalla Ragione).
- **Primary track:** A, lowest validation CE at 2,999,910,400 training tokens.
- **Research question:** at equal parameters, data and tokens, does moving the parameters of the static PLE table into additional transformer layers lower the validation CE of MiniPLE?
- **Hypothesis and mechanism:**
  - The static PLE table (32,768 × 18 × 64 = 37.7M parameters, 25.8% of the model) is underused at this scale.
  - Reducing ple_dim from 64 to 8 frees parameters. Spent on 7 extra layers (18 to 25), they act on every token and every context, and should lower the CE.
  - The ablation separates the reallocation of parameters from the extra depth.
  - On the 41M proxy (843M tokens), the reallocation gave −0.050 and −0.055 CE with two seeds; width alone gave −0.026 and −0.027.
- **Primary metric and success criterion:**
  - Full-vocabulary CE on the 128 frozen validation sequences, with `scripts/evaluate_loss.py` (batch 20, BF16) on the final checkpoint.
  - Success: CE(R-like) ≤ 3.0082439556717873 − 0.005 = 3.0032.
  - A difference smaller than 0.005 is inconclusive.
  - Small evaluator differences are handled by re-evaluating the baseline checkpoint on the same machine.
- **Control and treatment:**
  - Control: the supplied 3B baseline, not retrained, because the 4 training-data SHA256 match the manifest. 18 layers, ple_dim 64, d_ff 3072.
  - Candidate (R-like): 25 layers, ple_dim 8, d_ff 3072, attention pattern `GGLLLGLLLGLLLGLLLGLLLGLLG`.
  - Ablation (W-like): 18 layers, ple_dim 8, d_ff 4590, baseline attention pattern. Same reallocation, without extra depth.
  - Only the model shape changes, passed to `train.py` through command-line flags; `model.py` is not modified.
  - Everything else in `scripts/train.sh` stays fixed: data and order, seed 1337, batch 20 × 4 × 2048, schedule, learning rates, precision, compile, evaluation cadence.
  - R-like uses `--grad-checkpointing` (an official flag of `train.py`) for memory. It recomputes activations and leaves the training math unchanged.
- **Parameters and expected peak VRAM:**

  | | Baseline | R-like | W-like |
  |---|---|---|---|
  | Total = trainable | 146,496,016 | 146,746,000 (+0.17%) | 146,504,224 (+0.006%) |
  | Matrix-multiplication parameters per token (excluding lookup tables) | 108,748,432 | 140,192,600 | 141,785,776 |
  | Auxiliary | 0 | 0 | 0 |
  | Expected peak VRAM (micro-batch 20) | 19.25 GiB | ~5 GiB with checkpointing | ~23–24 GiB without checkpointing; checkpointing if it does not fit |

- **Starting point:** random initialisation, seed 1337, no inherited training budget.
- **Data:** canonical 3B data from `prepare_data.py` at commit `9d61d15`, SHA256 checked against `baselines/3b/data.sha256`; frozen tokenizer and validation set of the repository; mixture and order unchanged, no repeated exposure beyond the baseline recipe.
- **Budget, evaluation grid and schedule:** 2,999,910,400 tokens in 18,310 updates; validation every 250 updates and at the end; schedule of `scripts/train.sh` (warmup 10M, stage 1 2.1B, linear decay 0.9B, data mix from 1.5B, Muon 8e-4, AdamW 6e-4).
- **GPU and estimated GPU-hours:** one RTX 3090 (24 GB). Estimates: R-like ~17.5–20 h, W-like ~13.5–17.5 h, evaluations and benchmarks ~2 h; ~33–40 h in total.
- **Pilot, correctness check and ablation:**
  - Pilot: downscaled proxy (41M parameters, 843M tokens, T4) with control, R, W and variants (depth only, ple_dim 4, 12 layers), plus a second seed for R and W.
  - Correctness: without flags the model is identical to the original; parameter counts are checked by instantiating the model; a few trial updates check memory before the long run.
  - Ablation: W-like.
- **Stopping conditions:** runs go to the exact budget and stop only on technical failures (non-finite loss, OOM, divergence); `final_l3_mix.pt` is saved at the budget with its SHA256.
- **Final evaluation:** `evaluate_loss.py` on the final checkpoint; HellaSwag `acc_norm`, PIQA `acc`, ARC-Easy `acc`, ARC-Challenge `acc_norm` without `--limit`; CE-versus-tokens curves. Results are labelled development-set until an instructor test set is available.
- **References and code:** `spindro/miniple-challenge` at commit `9d61d15` plus the shape-flag patch. Levine et al. 2020 (arXiv:2006.12467); Liu et al. 2024, MobileLLM (arXiv:2402.14905); Hoffmann et al. 2022 (arXiv:2203.15556); Tay et al. 2023 (arXiv:2207.10551).
- **Known risks:** the proxy gain may not transfer to full scale; a single seed makes the result preliminary; checkpointing lengthens R-like by about 30%.

## Ledger at the time of the proposal

| Run | Change / hypothesis | Seed | Tokens | GPU-hours | Status | Next decision |
|---|---|---:|---:|---:|---|---|
| Control | Supplied baseline (18 layers, ple_dim 64) | 1337 | 2,999,910,400 | 0 (not retrained) | CE 3.0082 | – |
| Candidate | R-like: table → depth (25 layers, ple_dim 8) | 1337 | 2,999,910,400 | ~17.5–20 (estimate) | to run | success if CE ≤ 3.0032 |
| Ablation | W-like: table → width (18 layers, ple_dim 8, d_ff 4590) | 1337 | 2,999,910,400 | ~13.5–17.5 (estimate) | to run | R − W ≤ −0.005 → depth matters |

## Changes to the plan

- **W-like with gradient checkpointing (8 December).** Its memory probe without checkpointing reached 23.22 GiB reserved, too close to 24 GB, so the queue enabled checkpointing as planned for that case.
- **Second seed of R-like not run (9–10 December).** It was prepared (`training/coda_R_seed.sh`) but the 3090 stayed unavailable and the remaining credit was too low; the pod was terminated on 10 December.
- **noPLE added (26–27 December).** After the presentation the instructor asked for a run without PLE. We trained R-like with ple_dim 0 (139,791,560 parameters, inside the ±10% band). A no-PLE run at 18 layers was dropped before training because, with 106.5M parameters, it falls outside the Track A band. This run required `setup/patch_nople.py`, which modifies `model.py` only when ple_dim is 0.
- **Outcome against the criterion:** R-like reached 2.9652 (≤ 3.0032, success); R-like − W-like = −0.0146 (≤ −0.005, depth matters).
