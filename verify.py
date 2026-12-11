"""Verification on synthetic data (run on Colab CPU). Prints PASS/FAIL lines."""
import os, subprocess, sys
import numpy as np, pandas as pd, soundfile as sf, torch
from types import SimpleNamespace

os.makedirs("syn", exist_ok=True)
rng = np.random.default_rng(0)
words = "she go to school yesterday he have two cat they was happy we eats apples".split()
recs = []
for i in range(24):
    dur = rng.uniform(1, 4)
    sf.write(f"syn/{i}.wav", (rng.standard_normal(int(dur * 16000)) * 0.1).astype(np.float32), 16000)
    recs.append(dict(id=f"s{i}", filename=f"{i}.wav", transcript=" ".join(rng.choice(words, 6)), score=int(rng.integers(1, 6))))
# invalid rows
recs.append(dict(id="bad_missing", filename="nope.wav", transcript="hello there", score=3))
recs.append(dict(id="bad_score", filename="0.wav", transcript="hello there", score=9))
recs.append(dict(id="bad_text", filename="0.wav", transcript=None, score=3))
open("syn/corrupt.wav", "wb").write(b"not a wav")
recs.append(dict(id="bad_corrupt", filename="corrupt.wav", transcript="hi there", score=2))
sf.write("syn/sr8k.wav", np.zeros(8000, np.float32), 8000)
recs.append(dict(id="bad_sr", filename="sr8k.wav", transcript="hi there", score=2))
recs.append(dict(id="s_last", filename="1.wav", transcript="the last valid row", score=4))
pd.DataFrame(recs).to_csv("syn/data.csv", index=False)

import train as T
a = SimpleNamespace(id_col="id", path_col="filename", text_col="transcript", score_col="score")
rows, why = T.clean_dataframe(pd.read_csv("syn/data.csv"), "syn", a)
print("drop reasons", why)
assert len(rows) == 25 and sum(why.values()) == 5, "PASS/FAIL invalid-row filter"; print("PASS invalid-row filter")

# augmentation: train differs from eval, eval deterministic, SNR/gain in range
tr = T.SpokenGrammarDataset(rows, 2.0, True, 1); ev = T.SpokenGrammarDataset(rows, 2.0, False, 1)
assert torch.equal(ev[0]["wave"], ev[0]["wave"]) and not torch.equal(tr[0]["wave"], tr[0]["wave"])
assert len(tr[0]["wave"]) <= 32000; print("PASS aug off for eval / on for train / truncation")
w = np.sin(np.linspace(0, 400, 16000)).astype(np.float32); d = T.SpokenGrammarDataset(rows, 2.0, True, 3)
snrs = []
for _ in range(300):
    d.rng = np.random.default_rng(int(rng.integers(1e9)))
    o = d.augment(w); g = np.sqrt(np.mean(o ** 2) / np.mean(w ** 2)); snrs.append(20 * np.log10(g))
print("overall level change dB range", min(snrs), max(snrs)); assert -7 < min(snrs) and max(snrs) < 7; print("PASS gain/noise sane")

# worker seeding: two workers must not repeat draws; same seed -> same batches
tok = T.AutoTokenizer.from_pretrained("bert-base-uncased")
args = SimpleNamespace(max_audio_sec=2.0, batch_size=2, num_workers=2)
def run():
    l = T.make_loader(rows[:8], args, tok, True, 7)
    return [b["wave"][:, 100:104].clone() for b in l], [b["idx"].tolist() for b in l]
(r1, i1), (r2, i2) = run(), run()
assert all(torch.equal(x, y) for x, y in zip(r1, r2)) and i1 == i2; print("PASS same seed reproducible with 2 workers")
# distinct draws across workers: same waveform fetched by different workers must differ
ds = T.SpokenGrammarDataset([rows[0]] * 8, 2.0, True, 0)
l = torch.utils.data.DataLoader(ds, batch_size=1, num_workers=2, worker_init_fn=T.worker_init_fn,
                                collate_fn=lambda b: b[0]["wave"][:50], generator=torch.Generator().manual_seed(5))
outs = list(l)
assert len({o.numpy().tobytes() for o in outs}) == 8; print("PASS workers produce non-repeating augmentation")

# model: padding invariance, range, frozen, param groups
m = T.GrammarScorer(d=64); m.eval()
def batch(ids):
    ds = T.SpokenGrammarDataset([rows[i] for i in ids], 4.0, False)
    return T.Collator(tok)([ds[k] for k in range(len(ids))])
bb = batch([0, 1, 2, 3]); bb.pop("score"); bb.pop("idx")
with torch.no_grad():
    full = m(**bb)
    single = torch.cat([m(**{k: v for k, v in batch([i]).items() if k not in ("score", "idx")}) for i in range(4)])
print("batched", full, "single", single)
assert torch.allclose(full, single, atol=2e-3); print("PASS padding invariance (batched == one-by-one)")
assert full.min() >= 1 and full.max() <= 5; print("PASS range [1,5]")
assert all(not p.requires_grad for p in m.audio_enc.parameters()) and all(not p.requires_grad for p in m.text_enc.parameters())
m.train(); assert not m.audio_enc.training and not m.text_enc.training; print("PASS encoders frozen+eval in train()")
gs = T.build_param_groups(m, 1e-4, 1e-3, 0.01)
cnt = sum(len(g["params"]) for g in gs); assert cnt == sum(p.requires_grad for p in m.parameters())
for g in gs: print(g["name"], g["lr"], g["weight_decay"], len(g["params"]))
assert len(gs) == 4
nd = {id(p) for g in gs if g["weight_decay"] == 0 for p in g["params"]}
for n, p in m.named_parameters():
    if p.requires_grad and (n.endswith("bias") or "norm" in n.lower() or "layer_logits" in n or ".ln" in n):
        assert id(p) in nd, n
print("PASS 4 groups, no decay on bias/LN/layer scalars")
# gradient flow
m.train(); out = m(**bb); out.sum().backward()
miss = [n for n, p in m.named_parameters() if p.requires_grad and (p.grad is None or p.grad.abs().sum() == 0)]
print("params w/o grad:", miss)

# schedule
o = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=1.0); s = T.cosine_with_warmup(o, 3, 10)
lrs = []
for _ in range(10): lrs.append(o.param_groups[0]["lr"]); o.step(); s.step()
print("lr schedule", [round(x, 3) for x in lrs]); assert lrs[0] < lrs[2] <= 1 and lrs[-1] < 0.1; print("PASS warmup+cosine")

# end-to-end
def sh(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True); print(r.stdout[-3500:]); print(r.stderr[-800:] if r.returncode else ""); assert r.returncode == 0
sh("python train.py --train_csv syn/data.csv --audio_dir syn --epochs 2 --d 64 --max_audio_sec 3 --out syn/ck.pt --batch_size 4")
sh("python test.py --csv syn/data.csv --audio_dir syn --ckpt syn/ck.pt --out syn/preds.csv --max_audio_sec 3")
p = pd.read_csv("syn/preds.csv"); o = pd.read_csv("syn/data.csv")
assert list(p["id"]) == list(o["id"]) and len(p) == len(o)
assert p.pred_score.isna().sum() == 5 and p.pred_score.dropna().between(1, 5).all(); print("PASS preds.csv order + invalid rows blank")
print(p.head(3), p.tail(3))
