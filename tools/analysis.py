"""Two analyses of the frozen model's saved predictions (no model, no GPU, no tuning).

    python tools/analysis.py

Reads results/demo_preds_{val,test}.csv (p = calibrated p(false)) and results/FINAL_MODEL.json.

1. Risk-coverage (does "not sure" help?)
   Sort captions from most to least confident (confidence = max(p, 1-p)). Answering only the top share
   (the coverage) should make fewer mistakes (the risk). Decision at p >= 0.5, as in macro F1.
   Also marks the real operating point of the app: coverage = share that got "warn" or "read aloud",
   accuracy = accuracy over those answers.
   -> results/risk_coverage.csv, results/risk_coverage_points.csv, results/figures/risk_coverage.png

2. Planted-word analysis (which lies get caught?)
   For every planted wrong word in the test set: how often the lie was warned / read aloud.
   Exposure proxy: how often the same word was planted in VALIDATION. Val is a held-out slice of the
   same FOIL train file the model learned from, so it shows which words the model saw planted often.
   (The train split itself lives on Drive; run with --train path/to/train.csv to use it instead.)
   -> results/word_catch.csv, results/word_catch_groups.csv, results/figures/word_catch.png
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
GROUPS = [("never", 0, 0), ("1-4", 1, 4), ("5-20", 5, 20), ("21+", 21, 10 ** 9)]


def load(split):
    return pd.read_csv(RES / f"demo_preds_{split}.csv", keep_default_na=False)


def risk_coverage(df, steps=50):
    """Accuracy of the most confident `coverage` share of captions, for coverage 2%..100%."""
    y = df.label.to_numpy().astype(int)
    p = df.p.to_numpy()
    order = np.argsort(-np.maximum(p, 1 - p), kind="stable")
    right = ((p >= 0.5).astype(int) == y)[order]
    cum = np.cumsum(right) / np.arange(1, len(y) + 1)
    rows = []
    for c in np.linspace(1 / steps, 1, steps):
        k = max(1, int(round(c * len(y))))
        rows.append({"coverage": round(float(c), 4), "accuracy": float(cum[k - 1]), "risk": float(1 - cum[k - 1])})
    aurc = float(np.mean(1 - cum))                    # area under the risk-coverage curve (lower = better)
    return pd.DataFrame(rows), aurc


def operating_point(df, t_pass, t_flag):
    y, p = df.label.to_numpy().astype(int), df.p.to_numpy()
    warn, passed = p >= t_flag, p <= t_pass
    answered = warn | passed
    right = (warn & (y == 1)) | (passed & (y == 0))
    return float(answered.mean()), float(right.sum() / max(answered.sum(), 1))


def word_catch(test, exposure, t_pass, t_flag):
    lies = test[test.label == 1]
    seen = exposure.value_counts()
    g = lies.groupby("wrong_word").p.agg(
        n_test="size",
        warned=lambda p: (p >= t_flag).mean(),
        read_aloud=lambda p: (p <= t_pass).mean(),
        mean_p="mean")
    g["planted_in_train_pool"] = [int(seen.get(w, 0)) for w in g.index]
    g = g.reset_index().sort_values(["n_test", "wrong_word"], ascending=[False, True])
    groups = []
    for name, lo, hi in GROUPS:
        s = g[(g.planted_in_train_pool >= lo) & (g.planted_in_train_pool <= hi)]
        n = int(s.n_test.sum())
        groups.append({"times_planted": name, "words": len(s), "test_lies": n,
                       "warned": float((s.warned * s.n_test).sum() / max(n, 1)),
                       "read_aloud": float((s.read_aloud * s.n_test).sum() / max(n, 1))})
    return g.round(4), pd.DataFrame(groups).round(4)


def plot_rc(curves, points, path):
    fig, ax = plt.subplots(figsize=(6, 4))
    for (split, rc), color in zip(curves.items(), ["#104A55", "#9CC200"]):
        ax.plot(rc.coverage, rc.accuracy, color=color, lw=2, label=split)
        cov, acc = points[split]
        ax.scatter([cov], [acc], color=color, edgecolor="black", zorder=3, s=60)
        ax.annotate("app thresholds", (cov, acc), textcoords="offset points", xytext=(-40, -16), fontsize=8)
    ax.set_xlabel("coverage (share of captions answered)")
    ax.set_ylabel("accuracy on answered captions")
    ax.set_title("Risk-coverage: answering less often, more accurately")
    ax.grid(alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_words(groups, path):
    fig, ax = plt.subplots(figsize=(6, 3.6))
    labels = [f"{r.times_planted}\n({r.test_lies} lies)" for r in groups.itertuples()]
    ax.bar(labels, groups.warned, color="#104A55")
    for i, v in enumerate(groups.warned):
        ax.text(i, v + .02, f"{v:.0%}", ha="center")
    ax.set_ylim(0, 1)
    ax.set_xlabel("times the wrong word was planted in the training pool (val)")
    ax.set_ylabel("test lies warned")
    ax.set_title("Lies with rarely planted words slip through")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", help="optional train.csv to count planted words in train instead of val")
    args = ap.parse_args()
    info = json.loads((RES / "FINAL_MODEL.json").read_text())
    t_pass, t_flag = info["t_pass"], info["t_flag"]
    (RES / "figures").mkdir(exist_ok=True)

    curves, points, rows = {}, {}, []
    for split, name in [("val", "Validation"), ("test", "Shifted test")]:
        df = load(split)
        rc, aurc = risk_coverage(df)
        rc.insert(0, "split", split)
        curves[name] = rc
        points[name] = operating_point(df, t_pass, t_flag)
        full = float(rc.accuracy.iloc[-1])
        rows.append({"split": split, "aurc": round(aurc, 4), "accuracy_all": round(full, 4),
                     "app_coverage": round(points[name][0], 4), "app_accuracy": round(points[name][1], 4)})
        print(f"{name}: accuracy on all {full:.3f}; app answers {points[name][0]:.1%} "
              f"at accuracy {points[name][1]:.3f}; AURC {aurc:.3f}")
    pd.concat(curves.values()).round(4).to_csv(RES / "risk_coverage.csv", index=False)
    pd.DataFrame(rows).to_csv(RES / "risk_coverage_points.csv", index=False)
    plot_rc(curves, points, RES / "figures" / "risk_coverage.png")

    if args.train:
        tr = pd.read_csv(args.train, keep_default_na=False)
        exposure = tr[tr.label == 1].wrong_word
    else:
        val = load("val")
        exposure = val[val.label == 1].wrong_word
    words, groups = word_catch(load("test"), exposure, t_pass, t_flag)
    words.to_csv(RES / "word_catch.csv", index=False)
    groups.to_csv(RES / "word_catch_groups.csv", index=False)
    plot_words(groups, RES / "figures" / "word_catch.png")
    print(groups.to_string(index=False))


if __name__ == "__main__":
    main()
