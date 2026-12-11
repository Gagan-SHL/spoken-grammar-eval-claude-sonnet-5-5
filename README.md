# Spoken grammar scoring (CPU, PyTorch)
- `train.py` – data pipeline, model, training (`python train.py --train_csv data.csv --audio_dir wavs --epochs 3`)
- `test.py` – `python test.py --csv data.csv --audio_dir wavs --ckpt checkpoint.pt` → prints Pearson/RMSE, writes `preds.csv` (original row order; invalid rows get an empty prediction). Imports classes from `train.py`.
- `verify.py` – synthetic-data checks run on Colab CPU (invalid rows, aug, worker seeding, padding invariance, param groups, schedule, e2e train/test).

Choices: score = 1 + 4·sigmoid(x). Loss = 0.5·L1 + 0.5·MSE (L1 robust to label noise, MSE matches RMSE). LR 1e-4 for sequence layers (random init, few epochs; 1e-5 too slow) and 1e-3 for layer scalars/gate/head. wav2vec2-base is run per clip at true length because its GroupNorm makes zero-padded batches differ from single clips (found by verify.py). Checkpoint holds only trainable weights (best val RMSE); encoders reload from the hub. Expected CSV columns (overridable): id, filename, transcript, score.
