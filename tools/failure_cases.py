"""Failure cases (brief, Phase 4: "at least five failure cases with causes and fixes") for the frozen final model.

Run on Colab from the repo folder, with the Drive folders mounted (same setup as tools/stress_test.py):

    python tools/failure_cases.py --runs /content/drive/MyDrive/SecondLook_runs_rida \
                                  --data /content/drive/MyDrive/SecondLook

Cases are picked by fixed rules, one per root cause, so nobody hand-picks flattering or dramatic examples.
Nothing is tuned: temperature and thresholds come from results/FINAL_MODEL.json (fitted on val).

    A shift_word_prior        test: lie passed as true; its planted word is the most over-represented in test vs train
    B word_found_sentence_missed  test: the model points at the right word but still answers "read aloud"
    C typo_hides_lie          val: lie flagged when clean, passed as true after one typo in the planted word
    D wrong_photo             val: a true caption shown with another image's photo, still "read aloud"
    E false_alarm             val: true caption answered "warn" with the highest p_false
    F confident_miss          val: lie answered "read aloud" with the lowest p_false

The cause and fix columns are SUGGESTIONS from the aggregate results. The team must check every case
against its photo and rewrite the cause and fix in its own words.

Writes results/failure_cases.csv and results/figures/failure_{A..F}.png.
"""
import argparse
import json
import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from src.data import SecondLookDataset, get_vocab, load_features, load_split  # noqa: E402
from src.explain import model_view  # noqa: E402
from src.models import build_model  # noqa: E402
from stress_test import typo  # noqa: E402

FINAL = "S1_noisedrop_eff_seed2026"

SUGGESTED = {
    "A": ("shift_word_prior",
          "Word-prior shortcut under shift: this planted word is far more common in test than in train "
          "(foil-word distance 0.443), and the model learned how likely each word is to be planted.",
          "Balance planted words per object in training, or add training data with a test-like word mix "
          "(from a separate split, never from test)."),
    "B": ("word_found_sentence_missed",
          "The word head points at the planted word, but the sentence head (mean + max pooling) still says true: "
          "the two heads disagree and only the sentence head decides.",
          "Make the sentence decision use the word evidence (e.g. max word score, or a consistency loss), "
          "chosen on val."),
    "C": ("typo_hides_lie",
          "The misspelt planted word becomes <unk>. Text-noise augmentation only ever turned correct words into "
          "<unk>, so the model learned that <unk> is safe.",
          "Also put <unk> on the planted word during augmentation, use subword tokens, or answer 'not sure' "
          "when a key word is unknown."),
    "D": ("wrong_photo",
          "The model only checks single object words against photo regions. It was never trained on mismatched "
          "photo-caption pairs, so a wrong photo does not lower its confidence.",
          "Add mismatched pairs as negatives or an image-caption matching score, and answer 'not sure' when "
          "the match is low."),
    "E": ("false_alarm",
          "Check the photo: typical causes are a small or partly hidden object, or an object named by a rare "
          "word or synonym.",
          "Higher-resolution grid (more than 7x7), synonym-aware vocabulary, more examples of rare object words."),
    "F": ("confident_miss",
          "Check the photo: typical cause is a planted word that looks like the true object (same category) "
          "or a planted object that is also plausible in the scene.",
          "Fine-tune the photo encoder or use a stronger one, and add hard same-category foils in training."),
}


def answer(p, t_pass, t_flag):
    return "warn" if p >= t_flag else ("read aloud" if p <= t_pass else "not sure")


@torch.no_grad()
def predict(model, dataset, temperature):
    """p_false (temperature-scaled), flagged word index and word probabilities for every row."""
    out_p, out_idx, out_words = [], [], []
    for b in DataLoader(dataset, batch_size=256, shuffle=False):
        sent, word = model(b["input_ids"], b["attention_mask"], b["image"])
        out_p.append(torch.sigmoid(sent / temperature))
        out_idx.append(word.masked_fill(b["attention_mask"] == 0, -1e9).argmax(1))
        probs = torch.sigmoid(word)
        for i, n in enumerate(b["attention_mask"].sum(1).tolist()):
            out_words.append(probs[i, :n].tolist())
    return torch.cat(out_p).numpy(), torch.cat(out_idx).numpy(), out_words


@torch.no_grad()
def attention_map(model, dataset, i, word_index):
    b = dataset[i]
    _, _, attn = model(b["input_ids"][None], b["attention_mask"][None], b["image"][None], return_attn=True)
    return attn[0, word_index].reshape(7, 7).numpy()


def photo_path(data_dir, file_name):
    folder = file_name.split("_")[1] if file_name.count("_") >= 2 else ""
    path = Path(data_dir) / "data" / "images" / folder / file_name
    if path.exists():
        return path
    found = list((Path(data_dir) / "data" / "images").rglob(file_name))
    return found[0] if found else None


def figure(case, row, grid, photo, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1, 1.3]})
    if photo is not None:
        view = model_view(Image.open(photo).convert("RGB"))
        g = (grid - grid.min()) / (grid.max() - grid.min() + 1e-8)
        heat = np.asarray(Image.fromarray((g * 255).astype(np.uint8)).resize(view.size, Image.BICUBIC)) / 255.0
        axes[0].imshow(view)
        axes[0].imshow(heat, cmap="jet", alpha=0.45)
    else:
        axes[0].imshow(grid, cmap="jet")
        axes[0].set_title("photo not found: attention grid only", fontsize=8)
    axes[0].axis("off")
    words = row["caption"].split()
    shown = " ".join(f"[{w}]" if i == row["flagged_index"] else w for i, w in enumerate(words))
    text = (f"Case {case}: {row['category']} ({row['split']})\n\n"
            f"Caption: {textwrap.fill(shown, 60)}\n\n"
            f"Truth: {'FALSE, planted word: ' + row['wrong_word'] if row['label'] == 1 else 'TRUE'}"
            f"{'  (shown with another photo)' if row['photo_image_id'] != row['image_id'] else ''}\n"
            f"Model: p_false = {row['p_false']:.3f} -> {row['answer'].upper()}, flagged [{row['flagged_word']}]\n\n"
            f"{textwrap.fill('Suggested cause: ' + row['suggested_cause'], 70)}\n\n"
            f"{textwrap.fill('Suggested fix: ' + row['suggested_fix'], 70)}")
    axes[1].text(0, 1, text, va="top", fontsize=8, family="monospace")
    axes[1].axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="folder holding {run_id}/checkpoint.pt (Rida's Drive folder)")
    ap.add_argument("--data", required=True, help="Khadija's SecondLook folder with data/images and data/splits/*_meta.csv")
    args = ap.parse_args()
    torch.manual_seed(0)
    info = json.load(open(ROOT / "results" / "FINAL_MODEL.json"))
    T, t_pass, t_flag = info["temperature"], info["t_pass"], info["t_flag"]

    ck = torch.load(Path(args.runs) / FINAL / "checkpoint.pt", map_location="cpu")
    cfg = ck["config"]
    cfg["features"]["dir"], cfg["data"]["splits_dir"] = "features", "data/splits"
    model = build_model(cfg)
    model.load_state_dict(ck["model"])
    model.eval()
    vocab = get_vocab(cfg)
    max_len = int(cfg["data"].get("max_len") or 60)
    encoder = cfg["features"]["encoder"]

    splits, feats, preds, files = {}, {}, {}, {}
    for split in ["val", "test"]:
        df = load_split(split)
        features, index = load_features(encoder, split)
        ds = SecondLookDataset(df, features, index, vocab, max_len)
        splits[split], feats[split], preds[split] = df, (features, index), (ds, *predict(model, ds, T))
        meta = Path(args.data) / "data" / "splits" / f"{split}_meta.csv"
        files[split] = (dict(pd.read_csv(meta, dtype=str).drop_duplicates("image_id")[["image_id", "file_name"]]
                             .itertuples(index=False)) if meta.exists() else {})

    train = load_split("train")
    train_share = train[train.label == 1].wrong_word.value_counts(normalize=True)
    test_df = splits["test"]
    test_share = test_df[test_df.label == 1].wrong_word.value_counts(normalize=True)

    picked = []  # (case, split, dataset, row index, frame used, photo image_id)

    def frame_of(split):
        ds, p, idx, words = preds[split]
        f = splits[split].copy()
        f["p"], f["idx"] = p, idx
        f["answer"] = [answer(x, t_pass, t_flag) for x in p]
        return f

    val, test = frame_of("val"), frame_of("test")

    # A: lie passed as true on test, planted word most over-represented in test vs train.
    a = test[(test.label == 1) & (test.answer == "read aloud")].copy()
    a["ratio"] = [(test_share.get(w, 0) + 1e-6) / (train_share.get(w, 0) + 1e-4) for w in a.wrong_word]
    a = a.sort_values(["ratio", "p"], ascending=[False, True])
    picked.append(("A", "test", preds["test"][0], a.index[0], test, None))

    # B: test lie, right word pointed at, but answered "read aloud"; not the image used in A.
    b = test[(test.label == 1) & (test.idx == test.wrong_index) & (test.answer == "read aloud")
             & (test.image_id != test.loc[a.index[0], "image_id"])].sort_values("p")
    picked.append(("B", "test", preds["test"][0], b.index[0], test, None))

    # C: val lie flagged when clean; one typo in the planted word; largest drop to "read aloud".
    c_src = val[(val.label == 1) & (val.answer == "warn")].copy()
    rng = np.random.default_rng(0)
    typoed = c_src.copy()
    typoed["caption"] = [" ".join(typo(w, rng) if i == r.wrong_index else w for i, w in enumerate(r.caption.split()))
                         for r in c_src.itertuples()]
    typoed = typoed[typoed.caption != c_src.caption].drop(columns=["p", "idx", "answer"]).reset_index()
    c_ds = SecondLookDataset(typoed, *feats["val"], vocab, max_len)
    c_p, c_idx, _ = predict(model, c_ds, T)
    typoed["p"], typoed["idx"] = c_p, c_idx
    typoed["answer"] = [answer(x, t_pass, t_flag) for x in c_p]
    typoed["drop"] = val.loc[typoed["index"], "p"].to_numpy() - c_p
    c = typoed[typoed.answer == "read aloud"].sort_values("drop", ascending=False)
    if len(c):
        picked.append(("C", "val", c_ds, c.index[0], typoed, None))
    else:
        print("C: no typo turned a flagged lie into 'read aloud'")

    # D: val true caption shown with another image's photo, answered "read aloud" with the lowest p.
    true_val = val[val.label == 0].drop(columns=["p", "idx", "answer"]).reset_index(drop=True)
    ids = true_val.image_id.to_numpy()
    shift = np.random.default_rng(0).permutation(len(ids))
    other = ids[shift]
    same = other == ids
    other[same] = ids[(shift[same] + 1) % len(ids)]
    swapped = true_val.copy()
    swapped["photo_image_id"] = other
    swapped_feats = swapped.assign(image_id=other)
    d_ds = SecondLookDataset(swapped_feats, *feats["val"], vocab, max_len)
    d_p, d_idx, _ = predict(model, d_ds, T)
    swapped["p"], swapped["idx"] = d_p, d_idx
    swapped["answer"] = [answer(x, t_pass, t_flag) for x in d_p]
    d = swapped[swapped.answer == "read aloud"].sort_values("p")
    picked.append(("D", "val", d_ds, d.index[0], swapped, None))

    # E: val false alarm with the highest p. F: val confident miss with the lowest p.
    e = val[(val.label == 0) & (val.answer == "warn")].sort_values("p", ascending=False)
    picked.append(("E", "val", preds["val"][0], e.index[0], val, None))
    f = val[(val.label == 1) & (val.answer == "read aloud")].sort_values("p")
    picked.append(("F", "val", preds["val"][0], f.index[0], val, None))

    rows = []
    out_dir = ROOT / "results" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    for case, split, ds, i, frame, _ in picked:
        r = frame.loc[i]
        words = r.caption.split()
        flagged = int(min(r.idx, len(words) - 1))
        photo_id = r.get("photo_image_id", r.image_id) if "photo_image_id" in frame else r.image_id
        category, cause, fix = SUGGESTED[case]
        row = {"case": case, "category": category, "split": split, "image_id": r.image_id,
               "photo_image_id": photo_id, "caption": r.caption, "label": int(r.label), "wrong_word": r.wrong_word,
               "flagged_index": flagged, "flagged_word": words[flagged], "p_false": round(float(r.p), 4),
               "answer": r.answer, "train_share_of_planted_word": round(float(train_share.get(r.wrong_word, 0)), 4),
               "test_share_of_planted_word": round(float(test_share.get(r.wrong_word, 0)), 4),
               "suggested_cause": cause, "suggested_fix": fix}
        rows.append(row)
        position = frame.index.get_loc(i)
        grid = attention_map(model, ds, position, flagged)
        file_name = files[split].get(str(photo_id))
        photo = photo_path(args.data, file_name) if file_name else None
        figure(case, row, grid, photo, out_dir / f"failure_{case}.png")
        print({k: v for k, v in row.items() if k not in ("suggested_cause", "suggested_fix")})

    pd.DataFrame(rows).to_csv(ROOT / "results" / "failure_cases.csv", index=False)
    print(f"wrote {len(rows)} cases to results/failure_cases.csv and results/figures/failure_*.png")


if __name__ == "__main__":
    main()
