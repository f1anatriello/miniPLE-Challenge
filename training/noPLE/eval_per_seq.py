# Loss per sequenza sulla validazione congelata, per un checkpoint (BF16, batch 1, stesso modello dell'evaluator).
# Le prime 128 sequenze sono il set ufficiale; le altre (fino a 2441, senza ripetizioni) sono il controllo piu' ampio
# che il PROTOCOL chiama "broader checks". Uso: python eval_per_seq.py CHECKPOINT OUT.json [N]
import json, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path.cwd()))
from model import MiniPLE, MiniPLEConfig
from train import MemmapTokenLoader, autocast_context
ckpt, out = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 2441
dev = torch.device("cuda")
state = torch.load(ckpt, map_location="cpu", weights_only=False)
cfg = MiniPLEConfig.from_checkpoint(state["model_config"]); cfg.gradient_checkpointing = False
model = MiniPLE(cfg); model.load_state_dict(state["model"]); model.to(dev).eval(); del state
loader = MemmapTokenLoader(Path("baselines/validation/val_l2.bin"), 1, 2048, dev, seed=0)
assert n * 2048 + 1 <= len(loader.tokens), "troppe sequenze: si ripeterebbero dati"
loader.reset(0); losses = []; t0 = time.time()
with torch.no_grad():
    for _ in range(n):
        x, y = loader.next_batch(batch_size=1)
        with autocast_context(dev, torch.bfloat16):
            losses.append(float(model(x, y)))
Path(out).write_text(json.dumps({"checkpoint": ckpt, "n": n, "official_128": sum(losses[:128]) / 128,
                                 "all": sum(losses) / n, "per_sequence": losses}))
print(f"{ckpt}: CE prime 128 = {sum(losses[:128]) / 128:.6f} | CE su {n} = {sum(losses) / n:.6f} | {time.time() - t0:.0f} s")
