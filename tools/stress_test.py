"""Stress tests (brief, Phase 4) for the frozen final model, on val and on the shifted test set.

Run on Colab from the repo folder, after data/splits/*.csv and features/efficientnet_b0/{val,test}.npy
+ index CSVs are in place:

    python tools/stress_test.py --runs /content/drive/MyDrive/SecondLook_runs_rida

Nothing here is used to choose or tune anything: temperature and thresholds come from
results/FINAL_MODEL.json (fitted on val). Every perturbation uses a fixed seed.

Text perturbations (the caption changes, the label does not):
    typos_any      a share of words gets one typo (swap, delete or replace a letter); the planted
                   wrong word can be hit too, which hides the lie from the model
    typos_other    the same, but the planted wrong word is never touched
    truncate       keep the first share of words; a false caption is never cut before its wrong word
Photo perturbations (on the 7x7 feature grid):
    blank          all 49 regions set to zero (missing photo)
    swap           photos shuffled between captions (mismatched photo)
    cover          a share of the 49 regions set to zero (occlusion)

Writes results/stress_tests.csv and results/figures/stress_tests.png.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import SecondLookDataset, get_vocab, load_features, load_split  # noqa: E402
from src.models import build_model  # noqa: E402

FINAL = "S1_noisedrop_eff_seed2026"
LETTERS = "abcdefghijklmnopqrstuvwxyz"


# ------------------------------------------------------------ perturbations ----
def typo(word, rng):
    """One typo: swap two neighbouring letters, delete one, or replace one."""
    if len(word) < 2:
        return word
    i = int(rng.integers(len(word) - 1))
    kind = rng.choice(["swap", "delete", "replace"])
    if kind == "swap":
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    if kind == "delete":
        return word[:i] + word[i + 1:]
    new = rng.choice([c for c in LETTERS if c != word[i]])
    return word[:i] + new + word[i + 1:]


def add_typos(df, rate, spare_wrong_word, seed):
    rng = np.random.default_rng(seed)
    out = df.copy()
    captions = []
    for row in df.itertuples():
        words = row.caption.split()
        span = set()
        if spare_wrong_word and row.label == 1:
            span = set(range(row.wrong_index, row.wrong_index + max(len(row.wrong_word.split()), 1)))
        captions.append(" ".join(typo(w, rng) if (i not in span and rng.random() < rate) else w
                                 for i, w in enumerate(words)))
    out["caption"] = captions
    return out


def truncate(df, keep):
    """Keep the first `keep` share of words (at least 3). Labels and wrong_index stay valid."""
    out = df.copy()
    captions = []
    for row in df.itertuples():
        words = row.caption.split()
        n = max(3, int(np.ceil(keep * len(words))))
        if row.label == 1:
            n = max(n, row.wrong_index + max(len(row.wrong_word.split()), 1))
        captions.append(" ".join(words[:n]))
    out["caption"] = captions
    return out


def perturb_images(image, kind, level, generator):
    if kind == "blank":
        return torch.zeros_like(image)
    if kind == "swap":
        return image[torch.randperm(image.size(0), generator=generator)]
    if kind == "cover":
        keep = (torch.rand(image.shape[:2], generator=generator) >= level).float().unsqueeze(-1)
        return image * keep
    return image


# --------------------------------------------------------------- evaluation ----
@torch.no_grad()
def evaluate(model, dataset, temperature, t_pass, t_flag, image_kind=None, level=0.0, seed=0):
    generator = torch.Generator().manual_seed(seed)
    logits, labels, hits, n_false = [], [], 0, 0
    for b in DataLoader(dataset, batch_size=256, shuffle=False):
        image = perturb_images(b["image"], image_kind, level, generator)
        sent, word = model(b["input_ids"], b["attention_mask"], image)
        logits.append(sent)
        labels.append(b["label"])
        false = b["label"] == 1
        idx = word.masked_fill(b["attention_mask"] == 0, -1e9).argmax(1)
        hits += (idx[false] == b["wrong_index"][false]).sum().item()
        n_false += int(false.sum())
    z = torch.cat(logits).numpy().astype(np.float64)
    y = torch.cat(labels).numpy()
    p = 1 / (1 + np.exp(-z / temperature))
    pred = (p >= 0.5).astype(int)
    flag, passed = p >= t_flag, p <= t_pass
    answered = flag | passed
    return {
        "macro_f1": f1_score(y, pred, average="macro"),
        "recall_on_false": float(pred[y == 1].mean()),
        "word_acc": hits / max(n_false, 1),
        "not_sure_rate": float((~answered).mean()),
        "lies_passed_as_true": float(passed[y == 1].mean()),
        "accuracy_when_answering": float((((flag & (y == 1)) | (passed & (y == 0))).sum()) / max(answered.sum(), 1)),
    }


def plot(df, path):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, kinds, title in [(axes[0], ["typos_any", "typos_other"], "typos (share of words)"),
                             (axes[1], ["truncate"], "truncation (share of words kept)"),
                             (axes[2], ["cover"], "photo covered (share of regions)")]:
        for split, style in [("val", "-"), ("test", "--")]:
            clean = df[(df.split == split) & (df.perturbation == "none")].macro_f1.iloc[0]
            for kind in kinds:
                part = df[(df.split == split) & (df.perturbation == kind)].sort_values(
                    "level", ascending=(kind != "truncate"))
                xs = ([1.0] if kind == "truncate" else [0.0]) + part.level.tolist()
                ax.plot(xs, [clean] + part.macro_f1.tolist(), "o" + style, label=f"{split} {kind}")
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("macro F1")
        ax.legend(fontsize=7)
        if "truncation" in title:
            ax.invert_xaxis()
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="folder holding {run_id}/checkpoint.pt (Rida's Drive folder)")
    args = ap.parse_args()
    torch.manual_seed(0)
    info = json.load(open("results/FINAL_MODEL.json"))
    T, t_pass, t_flag = info["temperature"], info["t_pass"], info["t_flag"]

    ck = torch.load(Path(args.runs) / FINAL / "checkpoint.pt", map_location="cpu")
    cfg = ck["config"]
    cfg["features"]["dir"], cfg["data"]["splits_dir"] = "features", "data/splits"
    model = build_model(cfg)
    model.load_state_dict(ck["model"])
    model.eval()
    vocab = get_vocab(cfg)
    max_len = int(cfg["data"].get("max_len") or 60)

    rows = []
    for split in ["val", "test"]:
        df = load_split(split)
        features, index = load_features(cfg["features"]["encoder"], split)

        def run(name, level, frame=df, image_kind=None):
            ds = SecondLookDataset(frame, features, index, vocab, max_len)
            res = evaluate(model, ds, T, t_pass, t_flag, image_kind, level)
            unk = float((ds.input_ids == 1).sum() / ds.attention_mask.sum())
            rows.append({"split": split, "perturbation": name, "level": level, **res, "unk_share": unk})
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()})

        run("none", 0.0)
        for rate in [0.1, 0.2, 0.3]:
            run("typos_any", rate, add_typos(df, rate, spare_wrong_word=False, seed=0))
            run("typos_other", rate, add_typos(df, rate, spare_wrong_word=True, seed=0))
        for keep in [0.8, 0.6]:
            run("truncate", keep, truncate(df, keep))
        run("blank", 1.0, image_kind="blank")
        run("swap", 1.0, image_kind="swap")
        for level in [0.25, 0.5]:
            run("cover", level, image_kind="cover")

    out = pd.DataFrame(rows).round(4)
    Path("results/figures").mkdir(parents=True, exist_ok=True)
    out.to_csv("results/stress_tests.csv", index=False)
    plot(out, "results/figures/stress_tests.png")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
