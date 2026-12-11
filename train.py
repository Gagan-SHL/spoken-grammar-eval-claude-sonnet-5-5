"""Spoken grammar scoring (1-5) from audio + transcript. CPU-only PyTorch pipeline.

Model: frozen wav2vec2 + frozen BERT, learnable softmax layer sums, audio Transformer + attention
pooling, text BiGRU (packed) + mean/max pooling, text->audio cross attention, 3-way gated fusion,
MLP head. Score range is enforced as 1 + 4*sigmoid(x).

Expected CSV columns (configurable): id, filename (wav path relative to --audio_dir), transcript, score.
"""
import argparse
import math
import os
import random

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, Wav2Vec2Model

SR = 16000
MIN_SEC = 0.1  # wav2vec2 needs >= 400 samples to emit a frame


# ----------------------------------------------------------------------------- data
def clean_dataframe(df, audio_dir, a):
    """Return (list of valid row dicts incl. original position, dict of drop reasons).
    The subset is uncleaned: check score, transcript, file existence/readability, sample rate, length."""
    rows, reasons = [], {}

    def drop(why):
        reasons[why] = reasons.get(why, 0) + 1

    for pos, r in enumerate(df.to_dict("records")):
        rid = r.get(a.id_col, r.get(a.path_col))
        try:
            s = float(r[a.score_col])
        except (TypeError, ValueError, KeyError):
            drop("bad_score"); continue
        if not math.isfinite(s) or s < 1 or s > 5:
            drop("score_out_of_range"); continue
        t = r.get(a.text_col)
        if not isinstance(t, str) or not t.strip():
            drop("empty_transcript"); continue
        p = r.get(a.path_col)
        if not isinstance(p, str) or not p.strip():
            drop("no_path"); continue
        p = p if os.path.isabs(p) else os.path.join(audio_dir, p)
        if not os.path.isfile(p):
            drop("missing_file"); continue
        try:
            info = sf.info(p)
        except Exception:
            drop("unreadable_audio"); continue
        if info.samplerate != SR:
            drop("sample_rate_not_16k"); continue
        if info.frames < MIN_SEC * SR:
            drop("too_short"); continue
        rows.append(dict(pos=pos, id=rid, path=p, text=t.strip(), score=s))
    return rows, reasons


class SpokenGrammarDataset(Dataset):
    """Reads each wav lazily in __getitem__. truncate -> (train only) augment -> normalise."""

    def __init__(self, rows, max_audio_sec, train, seed=0):
        self.rows, self.train = rows, train
        self.max_samples = int(max_audio_sec * SR)
        self.rng = np.random.default_rng(seed)  # replaced per worker by worker_init_fn

    def __len__(self):
        return len(self.rows)

    def augment(self, w):
        gain_db = self.rng.uniform(-6, 6)
        w = w * 10 ** (gain_db / 20)
        snr_db = self.rng.uniform(15, 30)
        p = float(np.mean(w ** 2)) + 1e-10
        noise_std = math.sqrt(p / 10 ** (snr_db / 10))
        return w + self.rng.standard_normal(len(w)).astype(np.float32) * noise_std

    def __getitem__(self, i):
        r = self.rows[i]
        w, _ = sf.read(r["path"], frames=self.max_samples, dtype="float32", always_2d=True)  # truncate
        w = np.nan_to_num(w.mean(1))
        if self.train:
            w = self.augment(w)
        w = (w - w.mean()) / (w.std() + 1e-7)  # wav2vec2 zero-mean/unit-var preprocessing
        return dict(wave=torch.from_numpy(w.astype(np.float32)), text=r["text"],
                    score=r["score"], idx=i)


def worker_init_fn(worker_id):
    # torch.initial_seed() == base_seed + worker_id, base_seed drawn from the loader's seeded generator:
    # distinct per worker, per epoch, and reproducible for a fixed --seed.
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = np.random.default_rng(torch.initial_seed() % (2 ** 32))


class Collator:
    def __init__(self, tokenizer, max_text_len=128):
        self.tok, self.max_text_len = tokenizer, max_text_len

    def __call__(self, batch):
        lens = torch.tensor([len(b["wave"]) for b in batch])
        wave = torch.zeros(len(batch), int(lens.max()))
        for k, b in enumerate(batch):
            wave[k, : lens[k]] = b["wave"]
        enc = self.tok([b["text"] for b in batch], padding=True, truncation=True,
                       max_length=self.max_text_len, return_tensors="pt")
        return dict(wave=wave, wave_lens=lens, input_ids=enc["input_ids"],
                    attention_mask=enc["attention_mask"],
                    token_type_ids=enc.get("token_type_ids"),
                    score=torch.tensor([b["score"] for b in batch], dtype=torch.float32),
                    idx=torch.tensor([b["idx"] for b in batch]))


# ----------------------------------------------------------------------------- model
class LayerSum(nn.Module):
    """Learnable softmax-weighted sum over encoder layers (one scalar per layer)."""

    def __init__(self, n):
        super().__init__()
        self.layer_logits = nn.Parameter(torch.zeros(n))

    def forward(self, hidden_states):
        hs = torch.stack(list(hidden_states), 0)  # L,B,T,H
        w = torch.softmax(self.layer_logits, 0).view(-1, 1, 1, 1)
        return (w * hs).sum(0)


def masked_mean(x, m):  # x B,T,D ; m B,T bool
    m = m.unsqueeze(-1).to(x.dtype)
    return (x * m).sum(1) / m.sum(1).clamp(min=1)


class AttnPool(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.score = nn.Linear(d, 1)

    def forward(self, x, m):
        s = self.score(x).squeeze(-1).masked_fill(~m, float("-inf"))
        return (torch.softmax(s, 1).unsqueeze(-1) * x).sum(1)


class GrammarScorer(nn.Module):
    def __init__(self, audio_name="facebook/wav2vec2-base", text_name="bert-base-uncased",
                 d=256, dropout=0.1):
        super().__init__()
        self.audio_enc = Wav2Vec2Model.from_pretrained(audio_name)
        self.text_enc = AutoModel.from_pretrained(text_name)
        for p in list(self.audio_enc.parameters()) + list(self.text_enc.parameters()):
            p.requires_grad = False
        self.audio_enc.eval(); self.text_enc.eval()
        # wav2vec2-base (group norm) was trained without attention_mask; large "layer" variants use it.
        self.audio_uses_mask = self.audio_enc.config.feat_extract_norm == "layer"
        # audio stream
        self.audio_layers = LayerSum(self.audio_enc.config.num_hidden_layers + 1)
        self.audio_proj = nn.Linear(self.audio_enc.config.hidden_size, d)
        self.audio_tf = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout, batch_first=True)
        self.audio_pool = AttnPool(d)
        # text stream
        self.text_layers = LayerSum(self.text_enc.config.num_hidden_layers + 1)
        self.text_proj = nn.Linear(self.text_enc.config.hidden_size, d)
        self.gru = nn.GRU(d, d, batch_first=True, bidirectional=True)
        self.text_pool_proj = nn.Linear(4 * d, d)   # [mean ; max] of 2d each -> d
        self.text_seq_proj = nn.Linear(2 * d, d)    # token sequence (2d) -> d for cross attention
        # cross attention: text queries, audio keys/values
        self.cross = nn.MultiheadAttention(d, 4, dropout=dropout, batch_first=True)
        self.cross_ln = nn.LayerNorm(d)
        # fusion + head
        self.gate = nn.Linear(3 * d, 3 * d)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, 1))
        self.drop = nn.Dropout(dropout)

    def train(self, mode=True):
        super().train(mode)
        self.audio_enc.eval(); self.text_enc.eval()  # frozen encoders: never dropout
        return self

    def forward(self, wave, wave_lens, input_ids, attention_mask, token_type_ids=None):
        # ---- audio
        with torch.no_grad():
            flen = self.audio_enc._get_feat_extract_output_lengths(wave_lens)
            if self.audio_uses_mask:
                in_mask = (torch.arange(wave.shape[1])[None] < wave_lens[:, None]).long()
                hs = self.audio_enc(wave, attention_mask=in_mask, output_hidden_states=True).hidden_states
            else:
                # wav2vec2-base: GroupNorm in the first conv sees zero padding, so batched != single.
                # Encode each clip at its true length and pad the hidden states afterwards (exact).
                outs = [self.audio_enc(wave[i:i + 1, : int(n)], output_hidden_states=True).hidden_states
                        for i, n in enumerate(wave_lens)]
                hs = tuple(nn.utils.rnn.pad_sequence([o[l][0] for o in outs], batch_first=True)
                           for l in range(len(outs[0])))
        Tf = hs[0].shape[1]
        amask = torch.arange(Tf)[None] < flen[:, None]  # B,Tf True=valid
        x = self.audio_proj(self.drop(self.audio_layers(hs)))
        x = self.audio_tf(x, src_key_padding_mask=~amask)
        a = self.audio_pool(x, amask)
        # ---- text
        with torch.no_grad():
            kw = dict(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
            if token_type_ids is not None:
                kw["token_type_ids"] = token_type_ids
            to = self.text_enc(**kw)
        tmask = attention_mask.bool()
        h = self.text_proj(self.drop(self.text_layers(to.hidden_states)))
        packed = pack_padded_sequence(h, attention_mask.sum(1).cpu(), batch_first=True, enforce_sorted=False)
        g, _ = self.gru(packed)
        g, _ = pad_packed_sequence(g, batch_first=True, total_length=h.shape[1])  # B,Tt,2d (pad = 0)
        mean = masked_mean(g, tmask)
        mx = g.masked_fill(~tmask.unsqueeze(-1), float("-inf")).max(1).values
        t = self.text_pool_proj(torch.cat([mean, mx], -1))
        tseq = self.text_seq_proj(g)
        # ---- cross modal
        att, _ = self.cross(tseq, x, x, key_padding_mask=~amask)
        cseq = self.cross_ln(tseq + att)
        c = masked_mean(cseq, tmask)
        # ---- 3-way gated fusion (softmax across sources, per dimension)
        B, d = a.shape
        gate = torch.softmax(self.gate(torch.cat([a, t, c], -1)).view(B, 3, d), dim=1)
        fused = (gate * torch.stack([a, t, c], 1)).sum(1)
        # ---- head: bounded to [1,5] with 1 + 4*sigmoid
        return 1.0 + 4.0 * torch.sigmoid(self.head(fused).squeeze(-1))


# ----------------------------------------------------------------------------- optimisation
def build_param_groups(model, lr_seq, lr_head, wd):
    """4 groups: {seq layers, head-ish} x {decay, no-decay}. No decay for biases, norms, layer scalars."""
    head_prefixes = ("audio_layers.", "text_layers.", "gate.", "head.")
    buckets = {(h, nd): [] for h in (False, True) for nd in (False, True)}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_head = n.startswith(head_prefixes)
        no_decay = n.endswith("bias") or p.ndim < 2  # biases, LayerNorm weights, layer_logits
        buckets[(is_head, no_decay)].append(p)
    names = {(False, False): "seq_decay", (False, True): "seq_no_decay",
             (True, False): "head_decay", (True, True): "head_no_decay"}
    groups = []
    for k, ps in buckets.items():
        groups.append(dict(params=ps, lr=lr_head if k[0] else lr_seq,
                           weight_decay=0.0 if k[1] else wd, name=names[k]))
    return groups


def cosine_with_warmup(opt, warmup, total):
    def f(step):
        if step < warmup:
            return (step + 1) / max(1, warmup)
        prog = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))
    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def pearson(x, y):
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    if len(x) < 2 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def rmse(x, y):
    return float(np.sqrt(np.mean((np.asarray(x, np.float64) - np.asarray(y, np.float64)) ** 2)))


@torch.no_grad()
def predict(model, loader):
    model.eval()
    preds, trues, idxs = [], [], []
    for b in loader:
        p = model(b["wave"], b["wave_lens"], b["input_ids"], b["attention_mask"], b["token_type_ids"])
        preds.append(p); trues.append(b["score"]); idxs.append(b["idx"])
    return torch.cat(preds).numpy(), torch.cat(trues).numpy(), torch.cat(idxs).numpy()


def add_data_args(p):
    p.add_argument("--audio_dir", default=".")
    p.add_argument("--id_col", default="id")
    p.add_argument("--path_col", default="filename")
    p.add_argument("--text_col", default="transcript")
    p.add_argument("--score_col", default="score")
    p.add_argument("--max_audio_sec", type=float, default=10.0)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--num_workers", type=int, default=2)


def make_loader(rows, a, tok, train, seed):
    ds = SpokenGrammarDataset(rows, a.max_audio_sec, train, seed)
    g = torch.Generator(); g.manual_seed(seed)
    return DataLoader(ds, batch_size=a.batch_size, shuffle=train, num_workers=a.num_workers,
                      collate_fn=Collator(tok), worker_init_fn=worker_init_fn, generator=g)


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def main():
    p = argparse.ArgumentParser()
    add_data_args(p)
    p.add_argument("--train_csv", required=True)
    p.add_argument("--val_csv", default=None, help="if omitted, --val_frac of train rows is held out")
    p.add_argument("--val_frac", type=float, default=0.2)
    p.add_argument("--audio_model", default="facebook/wav2vec2-base")
    p.add_argument("--text_model", default="bert-base-uncased")
    p.add_argument("--d", type=int, default=256)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr_seq", type=float, default=1e-4,
                   help="projections/Transformer/GRU/cross-attn: randomly initialised, so above 1e-5 "
                        "to learn in a few epochs, small enough to stay stable")
    p.add_argument("--lr_head", type=float, default=1e-3,
                   help="layer-weight scalars, gate, MLP head: tiny/zero-init scalars need a larger rate")
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--w_l1", type=float, default=0.5, help="L1 robust to noisy labels")
    p.add_argument("--w_mse", type=float, default=0.5, help="MSE matches the RMSE metric")
    p.add_argument("--warmup_frac", type=float, default=0.1)
    p.add_argument("--clip_norm", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="checkpoint.pt")
    a = p.parse_args()
    seed_all(a.seed)
    torch.set_num_threads(max(1, os.cpu_count() or 1))

    df = pd.read_csv(a.train_csv)
    rows, why = clean_dataframe(df, a.audio_dir, a)
    print(f"train csv: {len(df)} rows, {len(rows)} valid, dropped: {why}")
    if a.val_csv:
        vrows, vwhy = clean_dataframe(pd.read_csv(a.val_csv), a.audio_dir, a)
        print(f"val dropped: {vwhy}")
    else:
        perm = np.random.default_rng(a.seed).permutation(len(rows))
        nv = max(1, int(len(rows) * a.val_frac))
        vrows = [rows[i] for i in perm[:nv]]; rows = [rows[i] for i in perm[nv:]]
    print(f"train={len(rows)} val={len(vrows)}")

    tok = AutoTokenizer.from_pretrained(a.text_model)
    model = GrammarScorer(a.audio_model, a.text_model, a.d)
    nfrozen = sum(q.numel() for q in model.parameters() if not q.requires_grad)
    ntrain = sum(q.numel() for q in model.parameters() if q.requires_grad)
    print(f"frozen params: {nfrozen:,}  trainable params: {ntrain:,}")
    groups = build_param_groups(model, a.lr_seq, a.lr_head, a.weight_decay)
    for gi, g in enumerate(groups):
        print(f"group {gi} [{g['name']}]: lr={g['lr']} weight_decay={g['weight_decay']} "
              f"tensors={len(g['params'])} params={sum(q.numel() for q in g['params']):,}")
    opt = torch.optim.AdamW([{k: v for k, v in g.items() if k != "name"} for g in groups])

    tl = make_loader(rows, a, tok, True, a.seed)
    vl = make_loader(vrows, a, tok, False, a.seed)
    total = a.epochs * len(tl)
    sched = cosine_with_warmup(opt, max(1, int(a.warmup_frac * total)), total)

    best = float("inf")
    for ep in range(1, a.epochs + 1):
        model.train()
        s = dict(l1=0.0, mse=0.0, total=0.0, gn=0.0); n = 0
        for b in tl:
            pred = model(b["wave"], b["wave_lens"], b["input_ids"], b["attention_mask"], b["token_type_ids"])
            l1 = F.l1_loss(pred, b["score"]); mse = F.mse_loss(pred, b["score"])
            loss = a.w_l1 * l1 + a.w_mse * mse
            opt.zero_grad()
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_([q for q in model.parameters() if q.requires_grad], a.clip_norm)
            opt.step(); sched.step()  # once per optimiser step
            k = len(b["score"])
            s["l1"] += l1.item() * k; s["mse"] += mse.item() * k; s["total"] += loss.item() * k
            s["gn"] += gn.item() * k; n += k
        pr, tr, _ = predict(model, vl)
        pc, rm = pearson(pr, tr), rmse(pr, tr)
        print(f"epoch {ep}/{a.epochs} L1={s['l1']/n:.4f} MSE={s['mse']/n:.4f} total={s['total']/n:.4f} "
              f"grad_norm(pre-clip, mean)={s['gn']/n:.4f} val_pearson={pc:.4f} val_rmse={rm:.4f} "
              f"lr={[round(g['lr'], 8) for g in opt.param_groups]}", flush=True)
        if rm < best or ep == 1:  # keep best-RMSE epoch
            best = rm
            # frozen encoders are not saved (reloaded from the hub by name)
            sd = {k: v for k, v in model.state_dict().items() if not k.startswith(("audio_enc.", "text_enc."))}
            torch.save(dict(state_dict=sd, args=vars(a), epoch=ep, val_rmse=rm, val_pearson=pc), a.out)
            print(f"saved checkpoint -> {a.out}")


if __name__ == "__main__":
    main()
