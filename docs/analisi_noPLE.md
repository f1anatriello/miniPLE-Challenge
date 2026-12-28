# Run noPLE (Track A): analisi dei risultati

Generata da `analizza_run.py` e completata a mano (costi, confronto appaiato, lettura, registro) il 2026-12-27 21:51. Fonti: `runs` (con coda.log); baseline `spindro/miniple-challenge` @ `9d61d15`, `baselines/3b/`. I commenti in corsivo sono regole automatiche: rileggili prima di usarli.

## Configurazione a confronto

| | Baseline 3B | R-like | noPLE |
|---|---|---|---|
| Layer / pattern | 18 / `GGLLLGLLLGLLLGLLLG` | 25 / `GGLLLGLLLGLLLGLLLGLLLGLLG` | 25 / `GGLLLGLLLGLLLGLLLGLLLGLLG` |
| PLE (canali) | 64 | 8 | 0 |
| d_model / d_ff | 640 / 3072 | 640 / 3072 | 640 / 3072 |
| Parametri totali | 146.496.016 | 146.746.000 (+0.17%) | 139.791.560 (-4.58%) |
| Matrici nascoste (Muon) | 87.7 M | 119.2 M (+36%) | 118.8 M (+35%) |
| Parametri AdamW (embedding, PLE, norme) | 58.8 M | 27.6 M | 21.0 M |
| Grad checkpointing | no | sì | no |

FLOP per token stimati (6·N su matrici Muon + testa di output, attenzione esclusa): noPLE = 1.29× baseline, R-like = 1.29× baseline. Iso-parametri e iso-token, **non iso-FLOP**.

## Loss

| Punto | Baseline | noPLE | Δ |
|---|---:|---:|---:|
| CE validazione finale (valutatore congelato) | 3.0082 | **2.9680** | **-0.0403** |
| Perplexity | 20.25 | 19.45 | -0.80 |
| Criterio di successo (≤ 3.00324) | | superato | margine +0.035 |

Δ CE di validazione per fase (grafico 02):

- fine stabile L2 (step 9000, 1.47 B token): -0.038
- fine stabile mix (step 12750, 2.09 B token): -0.035
- fine cooldown (step 18310, 3.00 B token): -0.040

*Il Δ non è monotono tra le fasi: guarda il grafico 02.*

Loss di training (stessi batch nei due run, quindi confronto diretto), Δ medio per fase: stabile L2 -0.044, stabile mix -0.037, cooldown -0.039, ultimi 500 step -0.042.

Prima validazione schedulata con CE ≤ 3.0082 (CE finale del baseline): step 16,750 = 2.74 B token (precedente: step 16,500, CE 3.0161). Diagnostica, non risultato di Track B: il punto cade dentro un cooldown pensato per 3 B token.

## Benchmark (zero-shot, suite completa, 0 richieste troncate)

| Task (metrica ufficiale) | Baseline | noPLE | Δ (pp) | IC 95% | z |
|---|---:|---:|---:|---:|---:|
| HellaSwag (acc_norm) | 32.60 | 33.76 | +1.16 | ±1.30 | 1.7 |
| PIQA (acc) | 64.85 | 64.64 | -0.22 | ±3.09 | -0.1 |
| ARC-Easy (acc) | 54.63 | 54.04 | -0.59 | ±2.83 | -0.4 |
| ARC-Challenge (acc_norm) | 26.37 | 26.02 | -0.34 | ±3.56 | -0.2 |

L'IC usa gli errori standard di lm-eval trattati come indipendenti (conservativo). *Nessuna differenza è distinguibile dal rumore.*
Metriche non ufficiali, per trasparenza: hellaswag acc +0.54, piqa acc_norm +1.52, arc_easy acc_norm -0.29, arc_challenge acc +2.22.

## Tempi, throughput, costi

| | Baseline (macchina del docente) | noPLE |
|---|---:|---:|
| Tempo trainer (start → complete) | 10.58 h | 13.54 h |
| Throughput mediano fase stabile | 83.4 k tok/s | 64.6 k tok/s |
| Throughput nel cooldown (softmax completa) | 75.3 k tok/s | 58.4 k tok/s |
| Picco memoria (train.log) | 19.25 GiB | 22.61 GiB |

Rallentamento in fase stabile: 1.29×. La baseline girava su un'altra macchina e senza gc: confronto indicativo.
Costo noPLE (da `coda.log`, a mano): sessione 1 dal lancio della coda (26/12 11:28 UTC) allo STOP dopo la validazione (27/12 01:15) = 13.8 h; sessione 2 per benchmark e passi finali (27/12 21:20–21:44, Pod riavviato con la GPU) ≈ 0.4 h. Totale GPU dalla coda ≈ **14.2 h × 0.52 $/h ≈ 7.4 $**, più il setup manuale prima della coda (repo, ambiente, dati da Kaggle; non registrato, ~0.5–0.7 h) e qualche centesimo di storage a Pod fermo.
Prova di memoria (micro-batch 20, softmax completa, senza gc): 22.09 GiB allocati, 22.46 GiB riservati, quindi niente gradient checkpointing (soglia 22.5 GiB). Picco reale in train.log 22.61 GiB allocati (nel cooldown).

## Anomalie e controlli

- Spike di loss (oltre 0.15 nats sopra la mediana mobile, dopo lo step 500): 0.
- Grad norm massima dopo lo step 500: 0.62 (baseline 0.59).
- Segmenti di training (eventi start in metrics.jsonl): 1 (nessun riavvio).
- Messaggi "Runtime error during autotuning … out of resource" in train.log: 36 (innocui se solo in compilazione: Inductor scarta configurazioni Triton troppo grandi per la 3090).
- Pause > 120 s tra log consecutivi: step 10440 (141 s), step 12820 (166 s). *Quelle intorno agli step 10,4k e 12,8k sono i cambi di candidati della sampled softmax (ricompilazione), presenti anche nella baseline.*
- CE del trainer a fine run 2.96799 vs CE del valutatore congelato 2.96799: differenza 0.00000 (entro tolleranza 0.001).

## Confronto R-like vs noPLE vs baseline

| | Baseline | R-like | noPLE | noPLE − R-like |
|---|---:|---:|---:|---:|
| CE validazione finale | 3.0082 | 2.9652 | 2.9680 | +0.0028 |
| Δ CE vs baseline | | -0.0430 | -0.0403 | |
| HellaSwag (acc_norm) | 32.60 | 34.30 | 33.76 | -0.54 (±1.31) |
| PIQA (acc) | 64.85 | 64.31 | 64.64 | +0.33 (±3.10) |
| ARC-Easy (acc) | 54.63 | 54.08 | 54.04 | -0.04 (±2.83) |
| ARC-Challenge (acc_norm) | 26.37 | 26.37 | 26.02 | -0.34 (±3.56) |
| FLOP/token vs baseline (stima) | 1.00× | 1.29× | 1.29× | |
| Throughput fase stabile | 83.4 k tok/s | 49.3 k tok/s | 64.6 k tok/s | |
| Tempo trainer | 10.58 h | 17.57 h | 13.54 h | |
| Picco memoria | 19.25 GiB | 4.56 GiB | 22.61 GiB | |

*Sulla CE R-like è migliore di 0.0028 nats.* Δ di validazione per fase: fine stabile L2 R-like -0.031 / noPLE -0.038; fine stabile mix R-like -0.036 / noPLE -0.035; fine cooldown R-like -0.043 / noPLE -0.040.
Un solo seed per run: la differenza va letta accanto alla differenza tra i 2 seed del proxy da 41 M (circa 0.005 nats).

### Confronto appaiato sequenza per sequenza (stessa 3090, `eval_per_seq.py` + `confronto.py`, bootstrap 10.000)

| Differenza | 128 sequenze ufficiali | Tutte le 2.441 sequenze | Sequenze in cui il primo è migliore |
|---|---:|---:|---:|
| noPLE − baseline | −0.0402 [−0.0438, −0.0367] | −0.0405 [−0.0413, −0.0397] | 98% |
| R-like − baseline | −0.0431 [−0.0467, −0.0395] | −0.0439 [−0.0447, −0.0431] | 98–99% |
| noPLE − R-like | +0.0029 [−0.0000, +0.0058] | +0.0034 [+0.0027, +0.0041] | 41–42% |

L'intervallo appaiato misura solo il rumore di valutazione (quali sequenze), non quello di addestramento (seed): con un seed per modello non dice quanto la differenza sia riproducibile.

## Lettura (scritta a mano)

- **Le PLE a ple_dim 8 valgono poco nel modello a 25 layer.** Togliendole (−6,95 M parametri, tutti in tabelle di lookup, FLOP praticamente invariati) la CE peggiora di 0,003 nats: sulle 2.441 sequenze la differenza è sistematica (IC +0,0027/+0,0041), sulle 128 ufficiali tocca lo zero. È meno della differenza tra due seed nel proxy (~0,005): da un solo seed non si può dire che sia reale.
- **Quasi tutto il guadagno di R-like viene dalla profondità.** noPLE ottiene −0,040 contro −0,043 di R-like, cioè circa il 93% del guadagno senza nessuna PLE.
- **Dinamica diversa:** senza PLE il modello impara più in fretta all'inizio (Δ −0,038 a fine stabile L2 contro −0,031 di R-like); R-like recupera durante la fase mix e passa davanti nel cooldown (−0,043 contro −0,040). Le tabelle PLE sembrano richiedere molti token per diventare utili.
- **Benchmark:** nessuna differenza fuori dal rumore, né contro il baseline né contro R-like.
- **Costo:** stesso calcolo di R-like ma senza gradient checkpointing (22,5 GiB su 24), quindi 13,5 h invece di 17,6 h di trainer.

## Registro della run

- 22/12: preparato notebook per noPLE-18L (106,5 M parametri). Abbandonata prima di spendere GPU: −27% di parametri, fuori dalla banda ±10% di Track A.
- 25/12: scelta tra noPLE con MLP uguale (139,8 M) e con d_ff 3282 (146,5 M, iso-parametri): scelta la prima, perché isola le PLE a FLOP invariati.
- 26/12 11:28 UTC: coda lanciata (RunPod, RTX 3090, eu-cz-1). Prova di memoria → niente gc. Training senza interruzioni (1 segmento), fine 27/12 01:09.
- 27/12 01:14: benchmark falliti. Il Pod nuovo aveva installato `tokenizers` 1.0.1 (uscita il 15/12, la repo chiede solo `>=0.20`), che ha tolto `Tokenizer.get_vocab_size`. Il training non usa il tokenizer (dati pretokenizzati), quindi non è toccato. Fissato `tokenizers==0.23.2` (la versione della baseline del docente) e rilanciata la coda: ha saltato le parti finite e rifatto solo benchmark e passi finali. `runs/pip_freeze_dopo_eval.txt` è del primo tentativo (1.0.1); `runs/pip_freeze.txt` è del secondo (0.23.2).
- 27/12 21:25–21:40: benchmark, CE per sequenza (baseline, noPLE, R-like), confronti, campioni. Pod fermato dallo stop automatico.

## Grafici

- `01_ce_validazione`: curve di CE di validazione noPLE vs baseline, fasi WSD e crossing.
- `02_delta_ce`: Δ CE noPLE − baseline nel tempo.
- `03_benchmark_delta`: Δ dei benchmark con IC 95%.
- `04_delta_train_loss`: Δ della loss di training (appendice).
- `05_ce_confronto`, `06_delta_ce_confronto`, `07_benchmark_confronto`: gli stessi tre grafici con R-like, noPLE e baseline insieme.

Ogni grafico c'è in `.png` e `.svg`. I numeri sono anche in `riepilogo.json`.
