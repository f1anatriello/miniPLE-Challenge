# Permette ple_dim = 0 in model.py: con ple_dim 0 il ramo PLE non viene costruito
# (niente tabella statica, niente proiezione contestuale, niente iniezione nei layer).
# Con ple_dim > 0 il modello e' identico all'originale (stessa inizializzazione, stessa loss).
# Ogni blocco modificato e' segnato con "# no-ple". Uso: python patch_nople.py <repo>/model.py
import sys
from pathlib import Path

path = Path(sys.argv[1]); src = path.read_text(); TAG = "  # no-ple"
if "no-ple" in src:
    sys.exit(print("model.py gia' modificato (no-ple)"))


def sub(old, new):
    global src
    assert src.count(old) == 1, f"patch: testo non trovato una sola volta:\n{old}"
    src = src.replace(old, new)


# 1. La validazione accetta ple_dim = 0
sub('''                     "ple_dim", "ce_chunk_size"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
''', f'''                     "ce_chunk_size"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{{name}} must be positive")
        if self.ple_dim < 0:{TAG}
            raise ValueError("ple_dim must be >= 0 (0 = no PLE)"){TAG}
''')
# 2. Blocco: nessuna iniezione PLE se ple_dim = 0
sub("        self.ple = PLEInjection(cfg)\n",
    f"        self.ple = PLEInjection(cfg) if cfg.ple_dim > 0 else None{TAG}\n")
sub("        x = x + self.ple(x, ple).to(x.dtype)\n",
    f"        if self.ple is not None:{TAG}\n            x = x + self.ple(x, ple).to(x.dtype)\n")
# 3. Modello: tabella statica e proiezione contestuale solo se ple_dim > 0
sub('''        self.ple_embedding = nn.Embedding(cfg.vocab_size, cfg.n_layers * cfg.ple_dim)
        self.ple_context_norm = nn.RMSNorm(cfg.d_model, eps=cfg.rms_eps)
        self.ple_context_proj = nn.Linear(
            cfg.d_model, cfg.n_layers * cfg.ple_dim, bias=False
        )
''', f'''        if cfg.ple_dim > 0:{TAG}
            self.ple_embedding = nn.Embedding(cfg.vocab_size, cfg.n_layers * cfg.ple_dim)
            self.ple_context_norm = nn.RMSNorm(cfg.d_model, eps=cfg.rms_eps)
            self.ple_context_proj = nn.Linear(
                cfg.d_model, cfg.n_layers * cfg.ple_dim, bias=False
            )
''')
# 4. Forward: nessun vettore PLE da passare ai layer se ple_dim = 0
sub("        layer_ples = self._build_ple(input_ids, token_emb).unbind(dim=2)\n",
    f"        if self.cfg.ple_dim > 0:{TAG}\n"
    "            layer_ples = self._build_ple(input_ids, token_emb).unbind(dim=2)\n"
    f"        else:{TAG}\n"
    "            layer_ples = [None] * self.cfg.n_layers\n")
path.write_text(src)
print("model.py modificato (no-ple)")
