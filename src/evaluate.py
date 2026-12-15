"""Evaluation on FOIL-COCO val / in-distribution test.

Two ways to run it:

    # 1. On Colab, with data/splits and features/ in place: predict with a saved run, save
    #    runs/{run_id}/preds_{split}.csv and append a row to results/runs.csv
    python -m src.evaluate --run runs/S1_noisedrop_eff_seed2026 --split val

    # 2. Anywhere: recompute the headline numbers from saved predictions (no GPU, no features)
    python -m src.evaluate --preds results/demo_preds_test.csv --calibrated

Metric definitions are the same as tools/stress_test.py and the dashboard:
- macro_f1, accuracy: true/false decision at p >= 0.5 (temperature does not move this cut)
- recall_on_false: share of false captions with p >= 0.5
- warn / not sure / read aloud: p >= t_flag / in between / p <= t_pass (t_pass, t_flag fitted on val)
- lies_passed_as_true: share of false captions answered "read aloud" (the costly error for a blind user)
- accuracy_when_answering: accuracy over captions that got "warn" or "read aloud"
- word_acc: share of false captions where the top word score is the planted wrong word
Temperature T and both thresholds come from results/FINAL_MODEL.json; nothing here is fitted.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

PRED_COLUMNS = ["id", "label", "p_false", "word_scores", "wrong_index"]
RUNS_CSV = "results/runs.csv"
FINAL_MODEL = "results/FINAL_MODEL.json"


def load_final_model(path=FINAL_MODEL):
    """Temperature and thresholds of the frozen model (fitted on val)."""
    info = json.loads(Path(path).read_text())
    return {"temperature": info["temperature"], "t_pass": info["t_pass"], "t_flag": info["t_flag"]}


def calibrate(p_false, temperature):
    """Temperature scaling on saved probabilities: sigmoid(logit(p) / T)."""
    p = np.clip(np.asarray(p_false, dtype=np.float64), 1e-7, 1 - 1e-7)
    return 1 / (1 + np.exp(-np.log(p / (1 - p)) / temperature))


def load_model(run_dir, device="cpu"):
    """Rebuild the model from runs/{run_id}/checkpoint.pt (vocab size read from the saved embedding)."""
    import torch
    from src.models import build_model

    ck = torch.load(Path(run_dir) / "checkpoint.pt", map_location=device)
    config = ck["config"]
    config["model"]["vocab_size"] = ck["model"]["embed.weight"].shape[0]
    model = build_model(config).to(device).eval()
    model.load_state_dict(ck["model"])
    return model, config


def predict(run_dir, split):
    """Load the checkpoint in run_dir and predict on a split (needs data/splits and features/).

    Returns:
        DataFrame with PRED_COLUMNS: id, label (gold), p_false (uncalibrated float),
        word_scores (per-token scores as a JSON string), wrong_index (predicted token index).
    """
    import torch
    from src.data import build_dataloader
    from src.train import predict_loader

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, config = load_model(run_dir, device)
    return predict_loader(model, build_dataloader(config, split), device)


def save_predictions(preds, run_dir, split):
    """Write runs/{run_id}/preds_{split}.csv with exactly PRED_COLUMNS."""
    path = Path(run_dir) / f"preds_{split}.csv"
    preds[PRED_COLUMNS].to_csv(path, index=False)
    return path


def decide(p_false, thresholds):
    """Map calibrated p_false to "read aloud", "warn" or "not sure" (thresholds chosen on val)."""
    p = np.asarray(p_false)
    out = np.full(p.shape, "not sure", dtype=object)
    out[p <= thresholds["t_pass"]] = "read aloud"
    out[p >= thresholds["t_flag"]] = "warn"
    return out


def gold_wrong_index(split, splits_dir="data/splits"):
    """Gold wrong_index per caption id, if the split CSV is available (else None)."""
    path = Path(splits_dir) / f"{split}.csv"
    if not path.exists():
        return None
    return pd.read_csv(path, keep_default_na=False)["wrong_index"].to_numpy()


def compute_metrics(preds, thresholds, calibrated=False, gold_index=None):
    """Return a dict of metrics for one prediction DataFrame (columns: label, p_false or p).

    calibrated: True when p is already divided by the temperature (results/demo_preds_*.csv).
    gold_index: gold wrong_index per row, to also report word_acc (needs predicted wrong_index).
    """
    y = preds["label"].to_numpy().astype(int)
    raw = preds["p"] if "p" in preds else preds["p_false"]
    p = np.asarray(raw, dtype=np.float64) if calibrated else calibrate(raw, thresholds["temperature"])
    pred = (p >= 0.5).astype(int)
    answer = decide(p, thresholds)
    warn, passed = answer == "warn", answer == "read aloud"
    answered = warn | passed
    lie = y == 1
    right = (warn & lie) | (passed & ~lie)
    m = {
        "n": int(len(y)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "accuracy": float((pred == y).mean()),
        "recall_on_false": float(pred[lie].mean()),
        "warn_on_false": float(warn[lie].mean()),
        "lies_passed_as_true": float(passed[lie].mean()),
        "true_warned": float(warn[~lie].mean()),
        "not_sure_rate": float((~answered).mean()),
        "accuracy_when_answering": float(right.sum() / max(answered.sum(), 1)),
    }
    if gold_index is not None and "wrong_index" in preds:
        hit = preds["wrong_index"].to_numpy()[lie] == np.asarray(gold_index)[lie]
        m["word_acc"] = float(hit.mean())
    return m


def measure_latency(run_dir, n_samples=100, seq_len=12):
    """Mean milliseconds per sample for the trained head on CPU (photo features precomputed).

    The full app time (photo encoder + head) is measured in tools/efficiency.py; this is the quick check.
    """
    import torch
    from src.data import CHANNELS

    model, config = load_model(run_dir)
    channels = CHANNELS[config["features"]["encoder"]]
    ids = torch.randint(2, 100, (1, seq_len))
    mask = torch.ones(1, seq_len, dtype=torch.long)
    image = torch.randn(1, 49, channels)
    with torch.no_grad():
        for _ in range(5):                                   # warm-up
            model(ids, mask, image)
        start = time.perf_counter()
        for _ in range(n_samples):
            model(ids, mask, image)
    return 1000 * (time.perf_counter() - start) / n_samples


def append_run_row(row, path=RUNS_CSV):
    """Append one row per run to results/runs.csv (run_id, split, metrics...)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)


def main():
    """Predict with --run (Colab) or read --preds (anywhere), then print and optionally save metrics."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="run folder with checkpoint.pt (predicts; needs data and features)")
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--preds", help="a saved predictions CSV instead of --run")
    ap.add_argument("--calibrated", action="store_true", help="--preds column p is already calibrated")
    ap.add_argument("--no-log", action="store_true", help="do not append to results/runs.csv")
    args = ap.parse_args()
    thresholds = load_final_model()

    if args.run:
        preds = predict(args.run, args.split)
        print("saved", save_predictions(preds, args.run, args.split))
        metrics = compute_metrics(preds, thresholds, gold_index=gold_wrong_index(args.split))
        metrics["head_ms_per_sample"] = round(measure_latency(args.run), 3)
        if not args.no_log:
            append_run_row({"run_id": Path(args.run).name, "split": args.split, **metrics})
    elif args.preds:
        metrics = compute_metrics(pd.read_csv(args.preds), thresholds, calibrated=args.calibrated)
    else:
        ap.error("give --run or --preds")
    for k, v in metrics.items():
        print(f"{k:26s} {v:.3f}" if isinstance(v, float) else f"{k:26s} {v}")


if __name__ == "__main__":
    main()
