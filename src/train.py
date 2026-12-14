"""Training entry point (shared by all three people).

    python -m src.train --config configs/my_run.yaml
    python -m src.train --config configs/my_run.yaml --overfit 200     # sanity test

Trains on train, picks the best epoch on VAL (macro F1), never touches M-HalDetect.
Writes to runs/{run_id}/: config.yaml, checkpoint.pt, log.csv, preds_val.csv, summary.json
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Subset

from src.data import IGNORE, UNK, build_dataloader
from src.models import build_model, count_parameters, count_with_backbone

PRED_COLUMNS = ["id", "label", "p_false", "word_scores", "wrong_index"]


def get(config, section, key, default):
    """config[section][key], falling back to default when missing or null."""
    value = (config.get(section) or {}).get(key)
    return default if value is None else value


def load_config(path):
    with open(path) as handle:
        return yaml.safe_load(handle)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_run_dir(config, runs_dir="runs"):
    run_dir = Path(runs_dir) / config["run_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)
    return run_dir


def to_device(batch, device):
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


# ---------------------------------------------------------------- loss ----
def focal_bce(logits, targets, gamma):
    """Binary focal loss: down-weights easy examples by (1 - p_t)^gamma."""
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = torch.exp(-bce)
    return ((1 - p_t) ** gamma * bce).mean()


def compute_loss(sent_logit, word_logits, batch, config, word_pos_weight=None):
    """loss = sentence_weight * sentence BCE + word_weight * word BCE.

    The word loss only uses tokens whose label is not IGNORE (-100), i.e. the
    tokens of FALSE captions. Loss types (ablation A3):
      plain    standard BCE
      weighted the wrong word is rare (1 token in ~10): pos_weight on the WORD loss
      focal    focal loss on both terms
    """
    kind = get(config, "loss", "type", "plain")
    sw = get(config, "loss", "sentence_weight", 1.0)
    ww = get(config, "loss", "word_weight", 0.5)
    y = batch["label"].float()
    word_labels = batch["word_labels"]
    mask = word_labels != IGNORE
    has_words = bool(mask.any())

    if kind == "focal":
        gamma = get(config, "loss", "focal_gamma", 2.0)
        sent = focal_bce(sent_logit, y, gamma)
        word = focal_bce(word_logits[mask], word_labels[mask].float(), gamma) if has_words else 0.0 * sent
    else:
        sent = F.binary_cross_entropy_with_logits(sent_logit, y)
        pw = word_pos_weight if kind == "weighted" else None
        word = (F.binary_cross_entropy_with_logits(word_logits[mask], word_labels[mask].float(), pos_weight=pw)
                if has_words else 0.0 * sent)
    return sw * sent + ww * word


def auto_pos_weight(dataset, device):
    """(# not-wrong tokens) / (# wrong tokens) in the training set."""
    labels = dataset.word_labels
    pos, neg = (labels == 1).sum().item(), (labels == 0).sum().item()
    return torch.tensor(neg / max(pos, 1), device=device)


# --------------------------------------------------------- augmentation ----
def augment(batch, config):
    """Ablation A4, applied to training batches only.
    none                  nothing
    noise                 Gaussian noise on photo features + random <unk> words
    noise_modality_dropout  the above + whole photo zeroed with probability p
    The wrong word itself is never replaced, so word labels stay correct.
    """
    mode = get(config, "augmentation", "mode", "none")
    if mode == "none":
        return batch
    batch = dict(batch)
    image = batch["image"]
    std = get(config, "augmentation", "noise_std", 0.1)
    image = image + std * image.std() * torch.randn_like(image)
    p_text = get(config, "augmentation", "text_noise_p", 0.1)
    ids = batch["input_ids"]
    drop = (torch.rand(ids.shape, device=ids.device) < p_text) & (batch["attention_mask"] == 1) \
        & (batch["word_labels"] != 1)
    batch["input_ids"] = ids.masked_fill(drop, UNK)
    if mode == "noise_modality_dropout":
        p = get(config, "augmentation", "modality_dropout_p", 0.2)
        keep = (torch.rand(image.size(0), 1, 1, device=image.device) >= p).float()
        image = image * keep
    batch["image"] = image
    return batch


# ----------------------------------------------------------- evaluation ----
@torch.no_grad()
def run_eval(model, loader, device, config, word_pos_weight=None):
    model.eval()
    probs, labels = [], []
    loss_sum, n, hit, n_foil = 0.0, 0, 0, 0
    for batch in loader:
        b = to_device(batch, device)
        sent, word = model(b["input_ids"], b["attention_mask"], b["image"])
        loss_sum += compute_loss(sent, word, b, config, word_pos_weight).item() * len(sent)
        n += len(sent)
        probs.append(torch.sigmoid(sent).cpu())
        labels.append(b["label"].cpu())
        pred_idx = word.masked_fill(b["attention_mask"] == 0, -1e9).argmax(1)
        foil = b["label"] == 1
        hit += (pred_idx[foil] == b["wrong_index"][foil]).sum().item()
        n_foil += foil.sum().item()
    probs, labels = torch.cat(probs).numpy(), torch.cat(labels).numpy()
    pred = (probs >= 0.5).astype(int)
    return {
        "loss": loss_sum / max(n, 1),
        "acc": float((pred == labels).mean()),
        "macro_f1": float(f1_score(labels, pred, average="macro")),
        "word_acc": hit / max(n_foil, 1),   # top-1: did we point at the wrong word?
    }


@torch.no_grad()
def predict_loader(model, loader, device):
    """Predictions in the team format: id, label, p_false, word_scores, wrong_index."""
    model.eval()
    rows = []
    for batch in loader:
        b = to_device(batch, device)
        sent, word = model(b["input_ids"], b["attention_mask"], b["image"])
        p = torch.sigmoid(sent).cpu().numpy()
        idx = word.masked_fill(b["attention_mask"] == 0, -1e9).argmax(1).cpu().numpy()
        scores = torch.sigmoid(word).cpu().numpy()
        lengths = b["attention_mask"].sum(1).cpu().numpy()
        for i in range(len(p)):
            rows.append({
                "id": int(b["id"][i]), "label": int(b["label"][i]), "p_false": float(p[i]),
                "word_scores": json.dumps([round(float(x), 4) for x in scores[i, : lengths[i]]]),
                "wrong_index": int(idx[i]),
            })
    return pd.DataFrame(rows, columns=PRED_COLUMNS)


# -------------------------------------------------------------- training ----
def make_optimizer(model, config):
    lr = get(config, "train", "lr", 1e-3)
    wd = get(config, "train", "weight_decay", 0.0)
    name = get(config, "train", "optimizer", "adam").lower()
    cls = torch.optim.AdamW if name == "adamw" else torch.optim.Adam
    return cls(model.parameters(), lr=lr, weight_decay=wd)


def subset_loader(loader, n, shuffle, seed):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(Subset(loader.dataset, list(range(n))), batch_size=loader.batch_size,
                      shuffle=shuffle, generator=generator)


def train(config, overfit=None, results_csv=None, save_test_preds=False):
    seed = int(config.get("seed", 0))
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() and get(config, "train", "device", "cuda") == "cuda"
                          else "cpu")
    run_dir = make_run_dir(config, get(config, "output", "runs_dir", "runs"))

    train_loader = build_dataloader(config, "train")
    val_loader = build_dataloader(config, "val")
    pos_weight = config.get("loss", {}).get("pos_weight") or None
    pos_weight = torch.tensor(float(pos_weight), device=device) if pos_weight else \
        auto_pos_weight(train_loader.dataset, device)
    if overfit:   # memorise a tiny set: if the loss does not go to ~0 there is a bug
        train_loader = subset_loader(train_loader, overfit, True, seed)
        val_loader = subset_loader(train_loader, overfit, False, seed)

    model = build_model(config).to(device)
    optimizer = make_optimizer(model, config)
    epochs = int(get(config, "train", "epochs", 20))
    patience = 10 ** 6 if overfit else int(get(config, "train", "patience", 5))
    clip = get(config, "train", "grad_clip", 1.0)
    params = count_parameters(model)
    total = count_with_backbone(model, config["features"]["encoder"])
    print(f"{config['run_id']}: {params:,} trainable params ({total:,} with frozen photo encoder) on {device}")

    log, best, best_epoch, bad = [], -1.0, 0, 0
    started = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, count = 0.0, 0
        for batch in train_loader:
            b = augment(to_device(batch, device), config)
            sent, word = model(b["input_ids"], b["attention_mask"], b["image"])
            loss = compute_loss(sent, word, b, config, pos_weight)
            optimizer.zero_grad()
            loss.backward()
            if clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            optimizer.step()
            total_loss += loss.item() * len(sent)
            count += len(sent)
        val = run_eval(model, val_loader, device, config, pos_weight)
        row = {"epoch": epoch, "train_loss": total_loss / count, **{f"val_{k}": v for k, v in val.items()}}
        log.append(row)
        print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
        if val["macro_f1"] > best + 1e-4:
            best, best_epoch, bad = val["macro_f1"], epoch, 0
            torch.save({"model": model.state_dict(), "config": config, "epoch": epoch}, run_dir / "checkpoint.pt")
        else:
            bad += 1
            if bad >= patience:
                print(f"early stop at epoch {epoch} (best epoch {best_epoch})")
                break
    minutes = (time.time() - started) / 60
    pd.DataFrame(log).to_csv(run_dir / "log.csv", index=False)

    # Reload the best epoch, then write predictions and the summary.
    model.load_state_dict(torch.load(run_dir / "checkpoint.pt", map_location=device)["model"])
    val = run_eval(model, val_loader, device, config, pos_weight)
    predict_loader(model, val_loader, device).to_csv(run_dir / "preds_val.csv", index=False)
    if save_test_preds:   # in-distribution test: only after settings are locked
        predict_loader(model, build_dataloader(config, "test"), device).to_csv(run_dir / "preds_test.csv", index=False)
    summary = {"run_id": config["run_id"], "model": config["model"]["name"], "seed": seed,
               **{f"val_{k}": v for k, v in val.items()}, "params": params, "params_with_backbone": total,
               "best_epoch": best_epoch, "epochs_run": len(log), "minutes": round(minutes, 2)}
    with open(run_dir / "summary.json", "w") as handle:
        json.dump(summary, handle, indent=2)
    if results_csv:
        Path(results_csv).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([summary]).to_csv(results_csv, mode="a", header=not Path(results_csv).exists(), index=False)
    print("best val:", {k: round(v, 4) for k, v in val.items()})
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--overfit", type=int, default=None, help="train on N samples to test the pipeline")
    parser.add_argument("--results", default=None, help="e.g. results/runs_rida.csv")
    parser.add_argument("--save-test-preds", action="store_true")
    args = parser.parse_args()
    train(load_config(args.config), args.overfit, args.results, args.save_test_preds)


if __name__ == "__main__":
    main()
