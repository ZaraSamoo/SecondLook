"""Copy what the demo needs into app/assets/ (run once on Colab, then upload the three files to GitHub):

    python tools/export_demo_assets.py --runs /content/drive/MyDrive/SecondLook_runs_rida

    app/assets/checkpoint.pt      frozen final model (weights + config only)
    app/assets/vocab.json         word -> id, built from data/splits/train.csv exactly as in training
    app/assets/final_model.json   temperature and thresholds (copy of results/FINAL_MODEL.json)
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import build_vocab, load_split  # noqa: E402

FINAL = "S1_noisedrop_eff_seed2026"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="folder holding FINAL/checkpoint.pt (Rida's Drive folder)")
    args = ap.parse_args()
    out = ROOT / "app" / "assets"
    out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(Path(args.runs) / "FINAL" / "checkpoint.pt", map_location="cpu")
    assert ck["config"]["run_id"] == FINAL, ck["config"]["run_id"]
    torch.save({"model": ck["model"], "config": ck["config"], "epoch": ck.get("epoch")}, out / "checkpoint.pt")
    vocab = build_vocab(load_split("train", ROOT / "data" / "splits"))
    (out / "vocab.json").write_text(json.dumps(vocab))
    shutil.copy(ROOT / "results" / "FINAL_MODEL.json", out / "final_model.json")
    print("vocab size:", len(vocab), "| wrote", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
