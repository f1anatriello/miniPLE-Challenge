# Confronto appaiato sequenza per sequenza tra due file perseq_*.json (stesse sequenze, stesso ordine).
# Differenza media (B - A) e intervallo al 95% con bootstrap (10.000 ricampionamenti, seed 0),
# sulle 128 sequenze ufficiali e su tutte quelle valutate. Uso: python confronto.py A.json B.json
import json, sys
import numpy as np
a, b = (json.load(open(f)) for f in sys.argv[1:3])
na, nb = (x["checkpoint"] for x in (a, b))
for n, lab in ((128, "prime 128 (set ufficiale)"), (min(a["n"], b["n"]), "tutte")):
    d = np.array(b["per_sequence"][:n]) - np.array(a["per_sequence"][:n])
    rng = np.random.default_rng(0)
    boot = d[rng.integers(0, n, size=(10_000, n))].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"{nb} - {na} | {lab}, n={n}: {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}], migliori {np.mean(d < 0):.0%} delle sequenze")
