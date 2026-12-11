"""Inference: load checkpoint, print Pearson/RMSE, write preds.csv (id, true score, predicted score)
in the original CSV row order. Rows that were invalid (dropped) get an empty prediction."""
import argparse

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from train import (GrammarScorer, add_data_args, clean_dataframe, make_loader, pearson, predict, rmse)


def main():
    p = argparse.ArgumentParser()
    add_data_args(p)
    p.add_argument("--csv", required=True)
    p.add_argument("--ckpt", default="checkpoint.pt")
    p.add_argument("--out", default="preds.csv")
    a = p.parse_args()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    ta = argparse.Namespace(**ck["args"])
    tok = AutoTokenizer.from_pretrained(ta.text_model)
    model = GrammarScorer(ta.audio_model, ta.text_model, ta.d)
    missing, unexpected = model.load_state_dict(ck["state_dict"], strict=False)
    assert not unexpected and all(m.startswith(("audio_enc.", "text_enc.")) for m in missing), (missing, unexpected)
    print(f"loaded checkpoint (epoch {ck['epoch']}, train-time val rmse {ck['val_rmse']:.4f})")

    df = pd.read_csv(a.csv)
    rows, why = clean_dataframe(df, a.audio_dir, a)
    print(f"{len(df)} rows, {len(rows)} valid, dropped: {why}")
    loader = make_loader(rows, a, tok, train=False, seed=0)  # no shuffle, no augmentation
    pr, tr, idx = predict(model, loader)

    pred_by_pos = {rows[i]["pos"]: float(pv) for i, pv in zip(idx, pr)}
    out = pd.DataFrame({
        "id": df[a.id_col] if a.id_col in df else df[a.path_col],
        "true_score": df[a.score_col],
        "pred_score": [pred_by_pos.get(i, np.nan) for i in range(len(df))],
    })
    out.to_csv(a.out, index=False)
    print(f"Pearson={pearson(pr, tr):.4f} RMSE={rmse(pr, tr):.4f} (n={len(pr)}); wrote {a.out}")


if __name__ == "__main__":
    main()
