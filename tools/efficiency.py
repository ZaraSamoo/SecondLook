"""Efficiency study (brief, Phase 3): INT8 dynamic quantization, CPU latency, size, and the trade-off plots.

Run on Colab (CPU runtime is enough) from the repo folder, after data/splits/*.csv and
features/{encoder}/{val,test}.npy + index CSVs are in place:

    python tools/efficiency.py --runs /content/drive/MyDrive/SecondLook_runs_rida

Writes:
    results/efficiency.csv                 one row per design: params, size, latency, val F1
    results/quantization.csv               final model FP32 vs INT8: F1, recall on false, ECE, size, latency
    results/figures/pareto_latency.png     val macro F1 vs end-to-end CPU latency, dominated designs marked
    results/figures/pareto_size.png        val macro F1 vs total size in MB (our model + FP32 photo encoder)

Latency is per sample (batch size 1), median of repeated runs, on CPU. End-to-end = photo encoder
(EfficientNet-B0 or MobileNetV3-Large features) + our model. Quantization does not touch the test set
for any choice: thresholds and temperature come from results/FINAL_MODEL.json (fitted on val).
"""
import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import build_dataloader  # noqa: E402
from src.models import BACKBONE_PARAMS, build_model, count_parameters, count_with_backbone  # noqa: E402

FINAL = "S1_noisedrop_eff_seed2026"
# One checkpoint per design (seed 13): latency and size do not depend on the seed.
DESIGNS = {
    "I0_eff": "I0_eff_seed13", "T0_eff": "T0_eff_seed13", "B0_eff": "B0_eff_seed13",
    "B1_eff": "B1_eff_seed13", "B2_eff": "B2_eff_seed13", "S1_eff": "S1_eff_seed13",
    "S1_mnv3": "S1_mnv3_seed13", "S1_noisedrop_eff (final)": FINAL,
}
ENCODERS = {"efficientnet_b0": ("efficientnet_b0", "EfficientNet_B0_Weights"),
            "mobilenetv3_large": ("mobilenet_v3_large", "MobileNet_V3_Large_Weights")}


def load_run(runs, run_id):
    ck = torch.load(Path(runs) / run_id / "checkpoint.pt", map_location="cpu")
    cfg = ck["config"]
    cfg["features"]["dir"] = "features"
    cfg["data"]["splits_dir"] = "data/splits"
    model = build_model(cfg)
    model.load_state_dict(ck["model"])
    return model.eval(), cfg


def size_mb(model):
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as handle:
        path = handle.name
    torch.save(model.state_dict(), path)
    size = os.path.getsize(path) / 1e6
    os.remove(path)
    return size


def median_ms(fn, n, warmup):
    times = []
    for i in range(n + warmup):
        start = time.perf_counter()
        fn()
        if i >= warmup:
            times.append(time.perf_counter() - start)
    return 1000 * float(np.median(times))


@torch.no_grad()
def head_latency_ms(model, dataset, n=200, warmup=20):
    """Our model only, one caption + one 49-region feature grid at a time."""
    samples = [dataset[i] for i in range(n + warmup)]
    it = iter(samples)

    def step():
        b = next(it)
        model(b["input_ids"][None], b["attention_mask"][None], b["image"][None])
    return median_ms(step, n, warmup)


@torch.no_grad()
def encoder_latency_ms(name, n=50, warmup=5):
    """Frozen photo encoder: one 224x224 photo -> 7x7 feature grid."""
    import torchvision
    fn_name, weights_name = ENCODERS[name]
    weights = getattr(torchvision.models, weights_name).IMAGENET1K_V1
    net = getattr(torchvision.models, fn_name)(weights=weights).features.eval()
    x = torch.randn(1, 3, 224, 224)
    return median_ms(lambda: net(x), n, warmup)


def ece(p, y, bins=15):
    """Same definition as in the training notebook (confidence of the predicted class)."""
    conf, correct = np.maximum(p, 1 - p), ((p >= 0.5).astype(int) == y)
    edges, total = np.linspace(0.5, 1, bins + 1), 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


@torch.no_grad()
def scores(model, cfg, split, temperature):
    logits, labels = [], []
    for b in build_dataloader(cfg, split):
        s, _ = model(b["input_ids"], b["attention_mask"], b["image"])
        logits.append(s)
        labels.append(b["label"])
    z = torch.cat(logits).numpy().astype(np.float64)
    y = torch.cat(labels).numpy()
    p = 1 / (1 + np.exp(-z / temperature))
    pred = (p >= 0.5).astype(int)
    return {"macro_f1": f1_score(y, pred, average="macro"), "recall_on_false": float(pred[y == 1].mean()),
            "ece": ece(p, y)}


def quantize(model):
    """INT8 dynamic quantization of the Linear and LSTM layers (weights INT8, activations quantized on the fly)."""
    try:
        return torch.ao.quantization.quantize_dynamic(model, {nn.Linear, nn.LSTM}, dtype=torch.qint8)
    except Exception as error:  # some torch versions cannot quantize a packed-sequence LSTM
        print("LSTM could not be quantized, quantizing Linear layers only:", error)
        return torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)


def int8_row(final, int8, fp32, encoder_ms):
    """INT8 point for the plots. Its F1 is the final model's 3-seed mean plus the change quantization caused on
    the seed-2026 checkpoint, so it is compared like for like with the other 3-seed means."""
    return {"design": "S1_noisedrop_eff INT8", "encoder": "efficientnet_b0", "params": final["params"],
            "params_with_encoder": final["params_with_encoder"], "size_mb": int8.size_mb,
            "total_size_mb": round(final["total_size_mb"] - final["size_mb"] + int8.size_mb, 2),
            "head_ms": int8.head_ms, "encoder_ms": round(encoder_ms, 2), "end_to_end_ms": int8.end_to_end_ms,
            "val_macro_f1": round(final["val_macro_f1"] + int8.val_macro_f1 - fp32.val_macro_f1, 4),
            "seeds": final["seeds"]}


def dominated(df, x, y):
    """A design is dominated if another one is at least as good on both axes and better on one."""
    out = []
    for i, row in df.iterrows():
        better = df[(df[x] <= row[x]) & (df[y] >= row[y]) & ((df[x] < row[x]) | (df[y] > row[y]))]
        out.append(", ".join(better.design) if len(better) else "")
    return out


def _draw(ax, df, x, xlabel, logx=False):
    for _, row in df.iterrows():
        dom = bool(row[f"dominated_by_{x}"])
        ax.scatter(row[x], row.val_macro_f1, marker="x" if dom else "o", s=60,
                   color="grey" if dom else "tab:blue")
        ax.annotate(row.design, (row[x], row.val_macro_f1), fontsize=7, xytext=(4, 3), textcoords="offset points")
    front = df[df[f"dominated_by_{x}"] == ""].sort_values(x)
    ax.plot(front[x], front.val_macro_f1, "--", color="tab:blue", label="Pareto front (not dominated)")
    ax.scatter([], [], marker="x", color="grey", label="dominated")
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("val macro F1")


def plot(df, x, xlabel, path, logx=False, zoom=None):
    """Scatter of val macro F1 against x. zoom=(x0, x1, y0, y1) adds a second, zoomed panel."""
    fig, axes = plt.subplots(1, 2 if zoom else 1, figsize=(12 if zoom else 6, 4.5), squeeze=False)
    _draw(axes[0, 0], df, x, xlabel, logx)
    axes[0, 0].legend(fontsize=8)
    if zoom:
        x0, x1, y0, y1 = zoom
        part = df[(df[x] >= x0) & (df[x] <= x1) & (df.val_macro_f1 >= y0) & (df.val_macro_f1 <= y1)]
        _draw(axes[0, 1], part, x, xlabel, logx)
        axes[0, 1].set_xlim(x0, x1)
        axes[0, 1].set_ylim(y0, y1)
        axes[0, 1].set_title("zoom", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="folder holding runs/{run_id}/checkpoint.pt (Rida's Drive folder)")
    args = ap.parse_args()
    torch.manual_seed(0)
    print("CPU threads:", torch.get_num_threads())
    ablation = pd.read_csv("results/ablation_table.csv").set_index("config")
    final_info = json.load(open("results/FINAL_MODEL.json"))
    temperature = final_info["temperature"]

    enc_ms = {name: encoder_latency_ms(name) for name in ENCODERS}
    print("photo encoder latency (ms):", {k: round(v, 1) for k, v in enc_ms.items()})

    rows, datasets = [], {}
    for design, run_id in DESIGNS.items():
        model, cfg = load_run(args.runs, run_id)
        encoder = cfg["features"]["encoder"]
        if encoder not in datasets:
            datasets[encoder] = build_dataloader(cfg, "val").dataset
        head = head_latency_ms(model, datasets[encoder])
        key = "S1_noisedrop_eff" if run_id == FINAL else design
        rows.append({"design": design, "encoder": encoder, "params": count_parameters(model),
                     "params_with_encoder": count_with_backbone(model, encoder), "size_mb": round(size_mb(model), 2),
                     "total_size_mb": round(size_mb(model) + 4 * BACKBONE_PARAMS[encoder] / 1e6, 2),
                     "head_ms": round(head, 2), "encoder_ms": round(enc_ms[encoder], 2),
                     "end_to_end_ms": round(head + enc_ms[encoder], 2),
                     "val_macro_f1": ablation.loc[key, "f1_mean"], "seeds": int(ablation.loc[key, "n"])})
        print(rows[-1])

    # INT8 dynamic quantization of the final model.
    model, cfg = load_run(args.runs, FINAL)
    qmodel = quantize(load_run(args.runs, FINAL)[0])
    quant = []
    for name, m in [("FP32", model), ("INT8 dynamic", qmodel)]:
        head = head_latency_ms(m, datasets["efficientnet_b0"])
        val, test = scores(m, cfg, "val", temperature), scores(m, cfg, "test", temperature)
        quant.append({"model": f"final {name}", "size_mb": round(size_mb(m), 2), "head_ms": round(head, 2),
                      "end_to_end_ms": round(head + enc_ms["efficientnet_b0"], 2),
                      **{f"val_{k}": round(v, 4) for k, v in val.items()},
                      **{f"test_{k}": round(v, 4) for k, v in test.items()}})
        print(quant[-1])
    quant = pd.DataFrame(quant)
    fp32, int8 = quant.iloc[0], quant.iloc[1]
    rows.append(int8_row(rows[-1], int8, fp32, enc_ms["efficientnet_b0"]))

    df = pd.DataFrame(rows)
    df["dominated_by_end_to_end_ms"] = dominated(df, "end_to_end_ms", "val_macro_f1")
    df["dominated_by_total_size_mb"] = dominated(df, "total_size_mb", "val_macro_f1")
    os.makedirs("results/figures", exist_ok=True)
    df["cpu_threads"] = torch.get_num_threads()
    df.to_csv("results/efficiency.csv", index=False)
    quant.to_csv("results/quantization.csv", index=False)
    plot(df, "end_to_end_ms", "end-to-end CPU latency per sample (ms)", "results/figures/pareto_latency.png",
         zoom=(df.end_to_end_ms.min() + 15, df.end_to_end_ms.max() + 1, 0.845, 0.875))
    plot(df, "total_size_mb", "total size (MB): our model + FP32 photo encoder", "results/figures/pareto_size.png")
    print(df.to_string(index=False))
    print(quant.to_string(index=False))


if __name__ == "__main__":
    main()
