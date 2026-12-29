# miniPLE Challenge - To PLE or Not To PLE? 🎭

<p align="center">
  <img src="1.jpg" alt="Team Fantastic Four banner" width="700">
</p>

Project for the course *Foundations of Data Science* (Sapienza University of Rome, A.Y. 2026/27).

**Team Fantastic Four**  -- Annika Unmüßig, Francesco Anatriello, Valentina Foschi, Ivan Dalla Ragione.

This repository contains the code, scripts and results of our submission to the
[miniPLE Challenge](https://github.com/spindro/miniple-challenge), Track A (lowest validation loss for the same
token budget). It does **not** contain a copy of the challenge code: every script starts from the official
repository at commit `9d61d15` and applies small, documented patches on top of it.

## Question

The official 3B baseline spends about 38.5M of its 146.5M parameters on Per-Layer Embedding (PLE) tables
(`ple_dim 64`). We asked whether those parameters are better spent on more Transformer computation, and if so
whether it is better to add **depth** (more layers) or **width** (a wider MLP), keeping the parameter count,
data, token budget (2,999,910,400 tokens), optimizer and schedule identical to the baseline.

| Model | Layers | d_ff | ple_dim | Parameters | Hidden (Muon) params |
|---|---:|---:|---:|---:|---:|
| Baseline (official) | 18 | 3072 | 64 | 146,496,016 | 87.7M |
| **R-like** (depth) | 25 | 3072 | 8 | 146,746,000 | 119.2M |
| **W-like** (width) | 18 | 4590 | 8 | 146,504,224 | 120.8M |

R-like and W-like have almost the same parameter count and almost the same compute per token
(about 1.29x and 1.30x the baseline), so the comparison between them isolates depth against width.

## Results (single seed 1337, preliminary; development set; RTX 3090)

| Model | Validation CE | ΔCE vs baseline | HellaSwag | PIQA | ARC-Easy | ARC-Challenge | Train time | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 3.0082 | 0 | 0.3260 | 0.6485 | 0.5463 | 0.2637 | 10.6 h* | |
| **R-like** | **2.9652** | **−0.0430** | 0.3430 | 0.6431 | 0.5408 | 0.2637 | 17.6 h | ~9.3 $ |
| W-like | 2.9798 | −0.0284 | 0.3379 | 0.6518 | 0.5345 | 0.2517 | 16.9 h | ~8.9 $ |
| noPLE (no PLE, 25 layers) | 2.9680 | −0.0403 | 0.3376 | 0.6464 | 0.5404 | 0.2602 | 13.5 h | ~7.4 $ |

\* The baseline is the **supplied** assignment control (`baselines/3b` of the challenge repository at `9d61d15`),
not a run we performed. We re-evaluated its checkpoint on our 3090 and obtained the same CE 3.0082. Benchmarks use the official metrics (acc_norm for HellaSwag and
ARC-Challenge, acc for PIQA and ARC-Easy).

- Both variants beat the baseline. R-like meets the success criterion we fixed before the run (CE ≤ 3.00324, see
  `docs/PROPOSAL.md`). Paired per sequence, R-like − baseline is −0.0431 [−0.0467, −0.0395] on the 128 official
  sequences and −0.0439 [−0.0447, −0.0431] on 2,441 sequences (`results/noPLE/finale/confronti.txt`).
- The gap to the baseline grows during training and is largest at the end of the cooldown.
- At comparable compute, depth gives about 1.5 times the gain of width (R-like better than W-like by 0.0146 nats).
- On the benchmarks only the HellaSwag gain of R-like (+1.7 points) is larger than the sampling noise.
- Limitations. One seed per model, so every result is a **preliminary** single-seed observation. All CE values are
  on the public **development set** (the 128 frozen validation sequences); no held-out test set was provided. The variants use about 30% more FLOPs per token than the baseline, so the
  comparison with the baseline is iso-parameter and iso-token but not iso-compute. R-like and W-like used
  gradient checkpointing to keep a safety margin below 24 GB (without it, W-like reached 23.2 GiB in the memory
  probe); it changes the run time, not the training math.

### Results in the format of the challenge template

| Configuration | Role | Params | Fixed CE | Target reached? | First crossing (prev. → first) | GPU-h | Peak VRAM |
|---|---|---:|---:|:---:|:---:|---:|---:|
| Baseline (supplied) | Control | 146,496,016 | 3.0082 | – | – | 10.6\* | 19.25 GiB\* |
| R-like | Candidate | 146,746,000 | **2.9652** | Yes | 3.0137 → 3.0055 (2.74B) | 17.9 | 4.54 GiB† |
| W-like | Ablation | 146,504,224 | 2.9798 | Yes | 3.0123 → 3.0045 (2.83B) | 17.0 | 4.8 GiB† |
| noPLE | Ablation | 139,791,560 | 2.9680 | Yes | 3.0161 → 3.0068 (2.74B) | 14.2 | 22.61 GiB |

Full-scale runs at the exact budget of 2,999,910,400 tokens (seed 1337, development set). Total, trainable and
deployed parameters coincide. Crossings are scheduled validations, without interpolation. GPU-hours include
evaluation and benchmarks. \* Supplied run on a different machine. † With gradient checkpointing.

### Supplied baseline and parity

We used the supplied control without retraining it, as allowed for Track A when the four training streams match
the canonical data manifest. Our prepared data matches `baselines/3b/data.sha256` on all files
(`results/environment/sha256_3090.txt`). Tokenizer, validation set, source order, mixture, token accounting and seed
1337 are unchanged.

| File | SHA256 |
|---|---|
| `baselines/3b/final_l3_mix.pt` (supplied checkpoint) | `c548e59d86edd069cdfb2e1a7d30740590106d27a99b0970d33f93fef440905a` |
| `stage1_l2.bin` | `9f00d14ab300ca87c502f5f7ac5a74b2a17c2acab62f82e9f8513501cbdde454` |
| `decay_l2.bin` | `138786abc20a07f3e162b815ac71029fe65dbfd07cec06ea013499b0323fe007` |
| `decay_l3_qa.bin` | `1c50faaeecd7f1b4dfbe3633c2482328336eab3125944c5cfde99382252f5b4c` |
| `decay_l3_style.bin` | `4781f76e372668310009b5f67578fb6393856212ac2853c3bf6554df4cd510de` |
| `tokenizer.json` | `78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272` |
| `val_l2.bin` | `cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8` |

Software differences from the supplied run are listed in `results/environment/` (pip freeze, GPU, driver).

### Ablation without PLE (noPLE)

Following the feedback received at the presentation, we trained R-like **without any PLE** (`ple_dim 0`):
25 layers, same attention pattern, d_ff 3072, 139,791,560 parameters (−4.6% vs. the baseline, −4.7% vs. R-like; inside the ±10% band). The PLE
tables are lookups, so noPLE has essentially the same compute per token as R-like. It fit in 24 GB without
gradient checkpointing (22.6 GiB peak), so it trained in 13.5 h instead of 17.6 h.

| Paired per-sequence difference (same GPU, bootstrap 95% CI) | 128 official sequences | 2,441 sequences |
|---|---:|---:|
| noPLE − baseline | −0.0402 [−0.0438, −0.0367] | −0.0405 [−0.0413, −0.0397] |
| noPLE − R-like | +0.0029 [−0.0000, +0.0058] | +0.0034 [+0.0027, +0.0041] |

- Removing the PLE from R-like costs only about 0.003 nats: noPLE keeps about 93% of R-like's gain over the
  baseline. The paired gap is consistent across sequences, but it is of the same order as the seed-to-seed
  variation measured on the 41M proxy (0.001–0.0025 nats for the same model, 0.0046 for R's gain over the
  control), so with one seed it is not a reliable effect. A second seed of R-like and noPLE is the next
  experiment needed to settle it.
- Without PLE the model learns faster early on; R-like catches up during the data-mix phase and is slightly ahead
  after the cooldown.
- No benchmark difference is larger than the sampling noise, against either the baseline or R-like.
- We first planned a no-PLE run at 18 layers too, but dropped it before training: with 106.5M parameters it is
  27% below the reference size, outside the Track A band.
- The first benchmark attempt failed because the fresh environment installed `tokenizers` 1.0.1, which removed
  `Tokenizer.get_vocab_size`. Training does not use the tokenizer; benchmarks were rerun after pinning
  `tokenizers==0.23.2`, the version of the official baseline.

Details: `results/noPLE/result.json`.

## Proxy experiments (Kaggle)

All design choices were screened on a 41.1M-parameter proxy (10 layers × 384, ple_dim 32, 843M tokens, the same
20.5 tokens per parameter and PLE-table share as the full model, fp16 on T4). In order: the cooldown shape and a
learning-rate floor gave no gain over the linear cooldown; a deeper proxy beat a wider one; zeroing the static PLE
table cost only 0.014 nats; moving the table's parameters into depth (14 layers, ple_dim 8) gave −0.055 nats,
against −0.009 for a Gemma-style √ple_dim scaling of the table and −0.027 for a wider MLP. The R/W ordering held
with a second seed (seed-to-seed noise 0.001–0.0025 nats). Each notebook and its result are listed in
`proxy/README_proxy.md`. The pilots used about 150 T4 GPU-hours (two runs per 2 × T4 session; details in
`results/LEDGER.md`).

## Demonstration

Text samples from the baseline, R-like and W-like checkpoints for 4 fixed prompts, chosen before generation (greedy
decoding, 64 new tokens, seed 1337, CPU, float32), are in `proxy/11_demo_samples.ipynb`; noPLE samples for the same
prompts (greedy, 64 tokens, generated on the 3090) are in `results/noPLE/finale/campioni_noPLE.jsonl`.
Failure case: on *"The main cause of the seasons on Earth is"* R-like, the model with the lowest CE, answers
wrongly ("the Earth's rotation") while the baseline gives the axial tilt. A 0.043-nat lower average CE does not
guarantee better answers on single factual prompts, consistent with the benchmarks (gain on HellaSwag only). All
models also fall into repetition loops under greedy decoding, independently of the architecture.

## Repository structure

The folders follow the stages of the work.

```
proxy/                 executed Kaggle notebooks of the pilots on the 41M proxy (numbered in run order):
                       data check, cooldown shape and LR floor, depth/width, PLE diagnosis, reallocation shapes,
                       second seed, demo samples; README_proxy.md maps each file to its Kaggle name and result
  source_versions/         the same notebooks before execution (no outputs)

setup/                 everything needed before training
  patch_shape.py           adds model-shape flags to train.py (layers, d_ff, ple_dim, attention pattern)
  patch_nople.py           makes --ple-dim 0 remove the PLE branch entirely (model.py unchanged for ple_dim > 0)
  prova_bench.py           short synthetic benchmark of memory and throughput
  prova_integrita.sh, prepara_dati.sh, prova_gc_extra.sh, prova_riepilogo.py
                           integrity test on a local RTX 4060 before renting the 3090 (environment, patches, memory and speed of the 
                           three configurations, evaluation of the official checkpoint)
  bench_4060/              measurements from the integrity test
  
training/              scripts used on the rented RTX 3090 (RunPod)
  coda_R_W.sh              queue for the two main runs: R-like, then W-like, with memory probe and benchmarks
  coda_noPLE.sh            queue for the no-PLE run: checks, memory probe, training, validation, benchmarks,
                           per-sequence CE, paired comparisons, samples, packaging
  noPLE/                   helpers used by that queue (eval_per_seq.py, confronto.py, stato.sh)
  coda_R_seed.sh           queue for the extra-seed rerun of R-like (not run)
  train_shape.sh           official scripts/train.sh with the shape arguments appended
  stato.sh                 progress check during a run
  
results/
  R-like/, W-like/, noPLE/
                       each with result.json (challenge metadata template), validation.json, evaluation.json
                       (4 full benchmarks), metrics.jsonl, train.log, benchmarks.log, checkpoint SHA256,
                       losses.png (official plot: training CE split by sampled-softmax candidate count, and
                       validation CE) and charts/ (comparison with the baseline, in Italian)
  LEDGER.md              all attempted runs (pilots, checks, full runs, failures) and total compute cost
  noPLE/finale/          per-sequence CE, paired comparisons, samples, data metadata
  environment/           pip freeze, GPU info, data SHA256, data_metadata.json, code diffs, queue log of the 3090 runs
  analizza_run.py        compares a run with the official baseline and produces charts/
  report_charts/         the two figures of the report (validation CE and ΔCE vs. baseline) and their scripts
  slide_charts.py, slide_charts/   charts used in the slides
  
docs/                  report (Fantastic4_Report.pdf), presentation slides (presentation.pdf) and the proposal
                       written before the full runs, with the later changes to the plan (PROPOSAL.md)
```

## Checkpoints

The final exact-budget checkpoints (`final_l3_mix.pt`, step 18,310) are too large for Git and are shared on
Google Drive (anyone with the link can download them).

| Run | Download | Size | SHA256 |
|---|---|---:|---|
| R-like | [R-like.pt](https://drive.google.com/file/d/1IZW0DVkb7dBC2jB9OZstpa2raQRiwAqO/view) | 1.28 GB | `c097911222e837a30110f9a7c293d092efb9c50ee854b1e4e480c57f28c8f55f` |
| W-like | [W-like.pt](https://drive.google.com/file/d/1ntCH-u1lzBAKQLugGYd6tk5MEz0Z6QRf/view) | 1.28 GB | `8fc4248e2055ca4608ece5b495e54c224001ea99fa9eb65d1661532506526ee2` |
| noPLE | [noPLE-25.pt](https://drive.google.com/file/d/1w14KE_fL8BFoKKIrFnvi2JlaZ0YU_TtP/view) | 1.20 GB | `866674fc101423ca7b69254cc495eb03776ad7ef77fd8d807c44b7b7a79cb607` |

To load and evaluate a checkpoint:

1. Clone the official repository at commit `9d61d15` and install it with `scripts/install.sh`.
2. Check the file with `sha256sum R-like.pt` against the table above.
3. For noPLE only, patch the model first with `python patch_nople.py model.py` (from `setup/`). R-like and
   W-like need no change to `model.py`: the checkpoint stores its own shape (layers, d_ff, ple_dim, attention
   pattern).
4. Validation CE on the frozen development set:
   `python scripts/evaluate_loss.py --checkpoint R-like.pt --data-dir baselines/validation --out validation.json`
   (expected 2.9652 for R-like, 2.9798 for W-like, 2.9680 for noPLE).
5. Benchmarks: `python scripts/evaluate.py --checkpoint R-like.pt --data-dir baselines/validation --out evaluation.json`
   (no `--limit`). Text generation: `python scripts/generate.py --checkpoint R-like.pt --data-dir baselines/validation --prompt "..."`.

## How to reproduce

1. Clone the official repository at commit `9d61d15` and install it with `scripts/install.sh`.
2. Prepare the official data (`scripts/download_data.py` or `prepare_data.py`) and check it against
   `baselines/3b/data.sha256`.
3. Create a folder `runpod/` in the repository root containing `training/coda_R_W.sh`,
   `setup/patch_shape.py` and `setup/prova_bench.py` (the queue looks for them in its own folder), then run
   `bash runpod/coda_R_W.sh fase1` (R-like) and `bash runpod/coda_R_W.sh fase2` (W-like).
   Each run takes about 17-18 hours on an RTX 3090.
4. noPLE: copy `training/coda_noPLE.sh`, `training/noPLE/*.py`, `setup/patch_shape.py`, `setup/patch_nople.py`
   and `setup/prova_bench.py` into one folder and run `bash coda_noPLE.sh` (one phase, about 14 hours; the queue
   applies both patches, runs the official unit tests, checks the data SHA256 and writes `runs/noPLE-25`).
   The training command it launches is
   `SHAPE_ARGS='--n-layers 25 --ple-dim 0 --d-ff 3072 --attention-pattern GGLLLGLLLGLLLGLLLGLLLGLLG' OUT_DIR=runs/noPLE-25 DATA_DIR=data/ultrafineweb_3b bash scripts/train_shape.sh`.
5. Evaluate a checkpoint with the official `scripts/evaluate_loss.py` and `scripts/evaluate.py` (benchmarks).
6. Analyse a finished run with
   `python results/analizza_run.py --runs runs --run W-like --confronta R-like`.

Script comments and log messages are in Italian. The scripts and logs call the no-PLE run `noPLE-25`; in this
repository it is named noPLE.

## Report and slides

- Report: [view](docs/Fantastic4_Report.pdf) or [download the PDF](../../raw/main/docs/Fantastic4_Report.pdf)
- Slides: [view](docs/presentation.pdf) or [download the PDF](../../raw/main/docs/presentation.pdf) (presentation of 18/12/2026)

## Acknowledgements

The miniPLE Challenge code, data pipeline, baseline and evaluation are by the course staff
([spindro/miniple-challenge](https://github.com/spindro/miniple-challenge)).
