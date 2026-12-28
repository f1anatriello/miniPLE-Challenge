#!/usr/bin/env bash
# Stato della coda noPLE-25 in breve (come stato.sh di dicembre). Uso: bash /workspace/runpod_nople/stato.sh
cd /workspace/miniple-challenge
if pgrep -f "coda_noPLE25.sh" >/dev/null; then echo "STATO: IN CORSO"; else echo "STATO: FERMO (finito o interrotto: guarda l'ultima riga qui sotto)"; fi
echo "--- ultime righe di coda.log"; tail -n 3 runs/coda.log
r=noPLE-25
if [[ -f runs/$r/train.log ]]; then
  line=$(grep "^step" runs/$r/train.log | tail -n 1)
  if [[ -n $line ]]; then
    echo "--- $r"; echo "$line"
    echo "$line" | python3 -c "
import sys,re
l=sys.stdin.read(); s,t=map(int,re.search(r'step\s+(\d+)/(\d+)',l).groups()); v=float(re.search(r'([\d,]+) tok/s',l).group(1).replace(',',''))
h=(t-s)*163840/max(v,1)/3600; print(f'avanzamento {100*s/t:.1f}% | mancano circa {h:.1f} h')"
  fi
fi
