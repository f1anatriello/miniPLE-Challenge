#!/usr/bin/env bash
# noPLE-25 sulla 3090 (RunPod), in una sola fase (vedi LEGGIMI.md):
#   controlli -> patch (forma + ple_dim 0) e autotest -> SHA256 dei dati -> rivalutazione del baseline
#   -> prova di memoria -> run noPLE-25 -> validazione e benchmark -> CE per sequenza, confronti appaiati,
#   campioni -> pacchetto /workspace/consegna_noPLE25.tar.gz
# noPLE-25 = R-like senza PLE: 25 layer, ple_dim 0, d_ff 3072, pattern di R-like, 139.791.560 parametri.
# Se il processo si interrompe, rilanciare lo stesso comando: salta cio' che e' finito e riprende da latest.pt.
set -uo pipefail
REPO=${REPO:-/workspace/miniple-challenge}
DATA=${DATA:-$REPO/data/ultrafineweb_3b}
CKPTS=${CKPTS:-/workspace/checkpoints}                     # facoltativo: R-like.pt e W-like.pt per i confronti appaiati
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)          # cartella con patch, prova_bench.py, eval_per_seq.py, confronto.py
PY=$REPO/.venv/bin/python
cd "$REPO" || exit 1
mkdir -p runs; LOG=runs/coda.log
log() { echo "$(date -Is) $*" | tee -a "$LOG"; }
die() { log "STOP: $*"; exit 1; }

NAME=noPLE-25
ARGS="--n-layers 25 --ple-dim 0 --d-ff 3072 --attention-pattern GGLLLGLLLGLLLGLLLGLLLGLLG"
EXPECTED_PARAMS=139791560
SHA_RLIKE=c097911222e837a30110f9a7c293d092efb9c50ee854b1e4e480c57f28c8f55f   # dal pacchetto delle run di dicembre
SHA_WLIKE=8fc4248e2055ca4608ece5b495e54c224001ea99fa9eb65d1661532506526ee2
SHA_BASE=c548e59d86edd069cdfb2e1a7d30740590106d27a99b0970d33f93fef440905a

log "=== avvio $NAME (GPU: $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)) ==="

# 1. Codice: flag di forma in train.py, ple_dim 0 in model.py, launcher = copia di scripts/train.sh con ${SHAPE_ARGS}
[[ $(git rev-parse HEAD) == 9d61d15* ]] || die "la repo non e' al commit 9d61d15 (git checkout 9d61d15)"
grep -q "shape-flags" train.py || "$PY" "$HERE/patch_shape.py" train.py || die "patch di train.py fallita"
grep -q "no-ple" model.py || "$PY" "$HERE/patch_nople.py" model.py || die "patch di model.py fallita"
if [[ ! -f scripts/train_shape.sh ]]; then
  "$PY" - <<'PYEOF' || die "launcher non creato"
from pathlib import Path
s = Path("scripts/train.sh").read_text()
old = '  "$@" 2>&1 | tee -a "$out_dir/train.log"\n'
assert s.count(old) == 1, "riga del launcher non trovata"
Path("scripts/train_shape.sh").write_text(s.replace(old, '  ${SHAPE_ARGS:-} "$@" 2>&1 | tee -a "$out_dir/train.log"\n'))
PYEOF
fi
git diff train.py > runs/train_py.diff; git diff model.py > runs/model_py.diff
diff scripts/train.sh scripts/train_shape.sh > runs/launcher.diff
git rev-parse HEAD > runs/commit.txt
nvidia-smi -q > runs/nvidia_smi.txt 2>&1; "$PY" -m pip freeze > runs/pip_freeze.txt 2>&1
"$PY" -c 'import torch,flash_attn,liger_kernel,datasets;print("torch",torch.__version__,"flash",flash_attn.__version__,"datasets",datasets.__version__)' | tee runs/environment.txt

# 1b. Autotest su CPU: test ufficiali; il baseline resta identico; il modello senza PLE ha i parametri attesi
if [[ ! -f runs/autotest_ok ]]; then
  CUDA_VISIBLE_DEVICES="" "$PY" -m unittest discover -s tests > runs/autotest.log 2>&1 || { tail -n 20 runs/autotest.log; die "test ufficiali falliti dopo la patch"; }
  CUDA_VISIBLE_DEVICES="" "$PY" - >> runs/autotest.log 2>&1 <<'PYEOF' || die "autotest del modello senza PLE fallito: vedi runs/autotest.log"
import torch
from model import MiniPLE, MiniPLEConfig
with torch.device("meta"):
    base = MiniPLE(MiniPLEConfig())
    nople = MiniPLE(MiniPLEConfig(n_layers=25, ple_dim=0, attention_pattern="GGLLLGLLLGLLLGLLLGLLLGLLG"))
assert base.num_parameters() == 146_496_016, base.num_parameters()
assert nople.num_parameters() == 139_791_560, nople.num_parameters()
assert not [n for n, _ in nople.named_parameters() if "ple" in n], "parametri PLE ancora presenti"
print("autotest OK: baseline 146.496.016, noPLE-25 139.791.560, nessun parametro PLE")
PYEOF
  touch runs/autotest_ok
fi
log "codice: patch applicate, test ufficiali e autotest OK"

# 2. Dati: SHA256 contro il manifest del baseline
if ! grep -q "frozen validation/tokenizer verified" runs/sha256_3090.txt 2>/dev/null; then   # scritto solo se entrambi i controlli passano
  (cd "$DATA" && sha256sum --check "$REPO/baselines/3b/data.sha256") > runs/sha256_3090.txt 2>&1 \
    || { cat runs/sha256_3090.txt; die "SHA256 dei dati NON coincide"; }
  CUDA_VISIBLE_DEVICES="" "$PY" train.py --data-dir "$DATA" --validate-data-only >> runs/sha256_3090.txt 2>&1 \
    || die "validate-data-only fallito"
fi
log "dati: SHA256 OK"

# 3. Baseline rivalutato su questa macchina (stesso evaluator della nostra run)
if [[ ! -f runs/baseline_validation.json ]]; then
  [[ -f baselines/3b/final_l3_mix.pt ]] || "$PY" scripts/download_checkpoints.py --checkpoint 3b
  "$PY" scripts/verify_artifacts.py --checkpoints 3b || die "checkpoint del baseline non verificato"
  "$PY" scripts/evaluate_loss.py --checkpoint baselines/3b/final_l3_mix.pt --data-dir baselines/validation \
    --batch-size 20 --out runs/baseline_validation.json || die "valutazione del baseline fallita"
fi
log "baseline rivalutato: $("$PY" -c 'import json;print(json.load(open("runs/baseline_validation.json"))["loss"])') (dicembre: 3.0082439556717873)"

# 4. Funzioni: prova di memoria a micro-batch 20 (caso peggiore: loss sul vocabolario completo), run, valutazione
probe() {  # $1 config, $2 nome file, $3 eventuale --gc
  [[ -f runs/$2.json ]] || "$PY" "$HERE/prova_bench.py" --repo "$REPO" --config "$1" --micro-batch 20 \
     --compile-mode max-autotune-no-cudagraphs ${3:-} --out "runs/$2.json" >> runs/memoria.log 2>&1
  "$PY" -c "import json;r=json.load(open('runs/$2.json'));print(r['status'],round(r.get('peak_reserved_gib',0),2),round(r.get('step_s',0),3))"
}

# Fino a 3 tentativi: se esiste latest.pt riprende da li'.
run() {  # $1 nome, $2 flag
  local name=$1 args=$2 out=runs/$1 try rc extra
  for try in 1 2 3; do
    [[ -f $out/final_l3_mix.pt ]] && { log "$name finita"; return 0; }
    extra=()
    if [[ -f $out/latest.pt ]]; then extra=(--resume "$out/latest.pt"); log "$name: riprende da latest.pt"
    elif [[ -e $out/metrics.jsonl ]]; then mv "$out" "${out}_tentativo_senza_checkpoint_$(date +%s)"; fi
    log "$name: avvio (tentativo $try) $args ${extra[*]:-}"
    SHAPE_ARGS="$args" OUT_DIR=$out DATA_DIR=$DATA bash scripts/train_shape.sh "${extra[@]}"; rc=$?
    log "$name: uscita con codice $rc"
    if [[ $rc != 0 ]] && grep -qi "out of memory" "$out/train.log" && [[ $args != *grad-checkpointing* ]]; then
      args="$args --grad-checkpointing"; log "$name: OOM -> continua con checkpointing (da dichiarare)"
    fi
  done
  [[ -f $out/final_l3_mix.pt ]]
}
evaluate() {  # validazione congelata + hash del checkpoint finale
  local out=runs/$1
  [[ -f $out/validation.json ]] || "$PY" scripts/evaluate_loss.py --checkpoint "$out/final_l3_mix.pt" \
     --data-dir baselines/validation --batch-size 20 --out "$out/validation.json" || die "validazione di $1 fallita"
  sha256sum "$out/final_l3_mix.pt" > "$out/final_l3_mix.sha256"
  log "$1: CE $("$PY" -c "import json;print(json.load(open('$out/validation.json'))['loss'])")"
}
benchmark() {  # suite completa a 4 task, senza --limit. Le librerie di valutazione si installano una volta,
               # con torch/numpy/datasets/tokenizers bloccati alle versioni del training.
  if [[ ! -f runs/eval_deps_ok ]]; then
    "$PY" -m pip freeze | grep -iE '^(torch|numpy|datasets|tokenizers|triton)==' > runs/constraints.txt
    "$PY" -m pip install -q -c runs/constraints.txt -r requirements-eval.txt >> runs/eval_install.log 2>&1 \
      || die "installazione di lm_eval fallita: vedi runs/eval_install.log"
    "$PY" -m pip freeze > runs/pip_freeze_dopo_eval.txt; touch runs/eval_deps_ok
  fi
  [[ -f runs/$1/evaluation.json ]] || "$PY" scripts/evaluate.py --checkpoint "runs/$1/final_l3_mix.pt" \
     --data-dir baselines/validation --batch-size 8 --out "runs/$1/evaluation.json" > "runs/$1/benchmarks.log" 2>&1 \
     || die "benchmark di $1 falliti: vedi runs/$1/benchmarks.log"
  log "$1: benchmark $("$PY" -c "import json;r=json.load(open('runs/$1/evaluation.json'))['results'];print(' | '.join(f'{k} {v[m]:.4f}' for k,m in [('hellaswag','acc_norm,none'),('piqa','acc,none'),('arc_easy','acc,none'),('arc_challenge','acc_norm,none')] for v in [r[k]]))")"
}

# 5. Memoria: prima senza checkpointing (come W-like); sopra 22,5 GiB o OOM -> checkpointing (come R-like)
if [[ -z "${GC:-}" ]]; then
  read -r ns nmem nstep <<< "$(probe nople25 mem_nople25)"
  log "memoria $NAME senza checkpointing: $ns, riservata $nmem GiB, $nstep s per micro-batch"
  if [[ $ns == ok ]] && "$PY" -c "import sys;sys.exit(0 if $nmem <= 22.5 else 1)"; then GC=0; else GC=1; fi
fi
if [[ $GC == 1 ]]; then
  read -r gs gmem gstep <<< "$(probe nople25 mem_nople25_gc --gc)"
  log "memoria $NAME con checkpointing: $gs, riservata $gmem GiB, $gstep s per micro-batch"
  [[ $gs == ok ]] || die "$NAME non entra nemmeno con checkpointing: vedi runs/memoria.log"
  ARGS="$ARGS --grad-checkpointing"
fi
log "$NAME: checkpointing = $GC"

# 6. Run, validazione congelata, benchmark
run "$NAME" "$ARGS" || die "$NAME non completata: vedi runs/$NAME/train.log"
evaluate "$NAME"
benchmark "$NAME"
[[ $(CUDA_VISIBLE_DEVICES="" "$PY" -c "import torch;from model import MiniPLE,MiniPLEConfig;s=torch.load('runs/$NAME/final_l3_mix.pt',map_location='cpu',weights_only=False);c=MiniPLEConfig.from_checkpoint(s['model_config']);m=MiniPLE(c);m.load_state_dict(s['model']);print(m.num_parameters())") == "$EXPECTED_PARAMS" ]] \
  || log "ATTENZIONE: il checkpoint di $NAME non ha $EXPECTED_PARAMS parametri"
log "=== RUN $NAME COMPLETATA: ora CE per sequenza, confronti e campioni (circa 30-60 min). NON fermare il Pod. ==="

# 7. Finale: ambiente, CE per sequenza (2441 sequenze), confronti appaiati, campioni, pacchetto
F=runs/finale; mkdir -p $F
{ echo "nproc: $(nproc)"; echo "OMP_NUM_THREADS=${OMP_NUM_THREADS:-non impostato}"
  "$PY" -c 'import torch;print("torch.get_num_threads:",torch.get_num_threads(),"| cuda",torch.version.cuda,"| cudnn",torch.backends.cudnn.version())'
  uname -a; head -2 /etc/os-release; python3.12 --version; } > $F/ambiente_extra.txt 2>&1
nvidia-smi -q -d POWER,CLOCK,PERFORMANCE,TEMPERATURE > $F/gpu_power_clock.txt 2>&1
nvidia-smi --query-gpu=name,uuid,driver_version,power.limit,clocks.max.sm,persistence_mode --format=csv > $F/gpu.csv
cp "$DATA/metadata.json" $F/data_metadata.json
sha256sum baselines/3b/final_l3_mix.pt > $F/baseline_final.sha256
grep -q "$SHA_BASE" $F/baseline_final.sha256 || log "ATTENZIONE: sha256 del baseline diverso da quello di dicembre"

# Checkpoint da valutare: baseline, noPLE-25, e R-like / W-like se caricati in $CKPTS con lo sha256 giusto
EVAL=("baseline:baselines/3b/final_l3_mix.pt" "$NAME:runs/$NAME/final_l3_mix.pt")
for pair in "R-like:$SHA_RLIKE" "W-like:$SHA_WLIKE"; do
  r=${pair%%:*}; sha=${pair#*:}; ck=$CKPTS/$r.pt
  if [[ -f $ck ]]; then
    [[ -f $F/${r}_sha_ok ]] || { [[ $(sha256sum "$ck" | cut -d' ' -f1) == "$sha" ]] && touch $F/${r}_sha_ok; }
    if [[ -f $F/${r}_sha_ok ]]; then EVAL+=("$r:$ck"); log "finale: $r caricato, sha256 OK"
    else log "finale: $ck ha uno sha256 diverso da quello di dicembre: NON usato"; fi
  else log "finale: $ck non presente: niente confronto appaiato con $r su questa macchina"; fi
done
for pair in "${EVAL[@]}"; do
  name=${pair%%:*}; ck=${pair#*:}
  [[ -f $F/perseq_$name.json ]] || "$PY" "$HERE/eval_per_seq.py" "$ck" "$F/perseq_$name.json" 2441 >> $F/perseq.log 2>&1 \
    || { log "finale: valutazione per sequenza di $name FALLITA (vedi $F/perseq.log)"; continue; }
  log "finale: $(tail -n 1 $F/perseq.log)"
done
: > $F/confronti.txt
for ref in baseline R-like W-like; do
  [[ -f $F/perseq_$ref.json && -f $F/perseq_$NAME.json ]] && "$PY" "$HERE/confronto.py" $F/perseq_$ref.json $F/perseq_$NAME.json >> $F/confronti.txt 2>&1
done
[[ -f $F/perseq_baseline.json && -f $F/perseq_R-like.json ]] && "$PY" "$HERE/confronto.py" $F/perseq_baseline.json $F/perseq_R-like.json >> $F/confronti.txt 2>&1
while read -r line; do log "confronto: $line"; done < $F/confronti.txt

# Campioni con prompt fissi (decodifica greedy: temperature 0, 64 token, seed 1337), come per R-like e W-like
PROMPTS=("The capital of France is" "Once upon a time, a small robot" "To make a cup of tea, first you" "The main cause of the seasons on Earth is")
out=$F/campioni_$NAME.jsonl
if [[ ! -s $out ]]; then
  for p in "${PROMPTS[@]}"; do
    "$PY" scripts/generate.py --checkpoint "runs/$NAME/final_l3_mix.pt" --data-dir "$DATA" --prompt "$p" \
      --max-new-tokens 64 --temperature 0 --seed 1337 --no-cuda-graph --no-compile >> $out 2>> $F/campioni.log
  done
  log "finale: campioni di $NAME salvati"
fi

# Pacchetto (tutto runs/ tranne i checkpoint) + copia degli script usati
mkdir -p runs/script_usati && cp "$HERE"/*.py "$HERE"/*.sh runs/script_usati/ 2>/dev/null
tar czf /workspace/consegna_noPLE25.tar.gz --exclude='*.pt' runs scripts/train_shape.sh
log "=== CODA COMPLETATA: scarica /workspace/consegna_noPLE25.tar.gz e runs/$NAME/final_l3_mix.pt (+ .sha256), poi puoi terminare il Pod ==="
