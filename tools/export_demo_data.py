"""Copy what the interactive dashboard tabs need into the repo (run once in Colab, after the freeze).

    python tools/export_demo_data.py --runs /content/drive/MyDrive/SecondLook_runs_rida \
                                     --data /content/drive/MyDrive/SecondLook

Writes
  results/demo_preds_{val,test}.csv  id, image_id, caption, label, wrong_word, p  (p = calibrated p(false))
  app/game/game.csv + app/game/*.jpg  10 validation photos with one caption each, for the "Your turn" game

Nothing is trained or tuned here: p is the frozen model's saved prediction, divided by the temperature
from results/FINAL_MODEL.json. Game photos come from the validation split, never from the test split.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
N_GAME = 10


def find_split(split, data_dir):
    for d in [ROOT / "data" / "splits", Path(data_dir) / "data" / "splits", Path(data_dir) / "splits"]:
        if (d / f"{split}.csv").exists():
            return d
    raise FileNotFoundError(f"{split}.csv not found in data/splits or {data_dir}")


def photo_path(data_dir, file_name):
    folder = file_name.split("_")[1] if file_name.count("_") >= 2 else ""
    path = Path(data_dir) / "data" / "images" / folder / file_name
    if path.exists():
        return path
    found = list((Path(data_dir) / "data" / "images").rglob(file_name))
    return found[0] if found else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="Rida's Drive folder holding {run_id}/preds_{split}.csv")
    ap.add_argument("--data", required=True, help="Khadija's SecondLook folder (data/images, data/splits)")
    args = ap.parse_args()
    info = json.load(open(ROOT / "results" / "FINAL_MODEL.json"))
    run, T = info["run_id"], info["temperature"]

    frames = {}
    for split in ["val", "test"]:
        splits_dir = find_split(split, args.data)
        df = pd.read_csv(splits_dir / f"{split}.csv", keep_default_na=False)
        preds = pd.read_csv(Path(args.runs) / run / f"preds_{split}.csv").set_index("id")
        assert len(preds) == len(df), f"{split}: {len(preds)} predictions for {len(df)} captions"
        raw = preds.p_false.reindex(range(len(df))).to_numpy().clip(1e-7, 1 - 1e-7)
        p = 1 / (1 + np.exp(-np.log(raw / (1 - raw)) / T))       # same temperature as the app
        out = pd.DataFrame({"id": range(len(df)), "image_id": df.image_id, "caption": df.caption,
                            "label": df.label.astype(int), "wrong_word": df.wrong_word, "p": p.round(5)})
        out.to_csv(ROOT / "results" / f"demo_preds_{split}.csv", index=False)
        frames[split] = (out, splits_dir)
        print(f"results/demo_preds_{split}.csv: {len(out)} rows")

    # game: 10 validation photos, half shown with the true caption and half with the planted lie
    val, splits_dir = frames["val"]
    meta_path = splits_dir / "val_meta.csv"
    meta = pd.read_csv(meta_path, dtype=str).drop_duplicates("image_id") if meta_path.exists() else None
    files = dict(zip(meta.image_id, meta.file_name)) if meta is not None else {}
    rng = np.random.default_rng(0)
    game_dir = ROOT / "app" / "game"
    game_dir.mkdir(parents=True, exist_ok=True)
    rows, images = [], list(dict.fromkeys(val.image_id))
    for image_id in rng.permutation(images):
        if len(rows) == N_GAME:
            break
        path = photo_path(args.data, files.get(str(image_id), "")) if files else None
        if path is None:
            continue
        want = len(rows) % 2                                         # alternate true / false
        pick = val[(val.image_id == image_id) & (val.label == want)]
        if pick.empty:
            continue
        r = pick.iloc[0]
        name = f"{len(rows):02d}.jpg"
        im = Image.open(path).convert("RGB")
        im.thumbnail((480, 480))
        im.save(game_dir / name, quality=85)
        rows.append({"file": name, "caption": r.caption, "label": int(r.label), "wrong_word": r.wrong_word})
    order = rng.permutation(len(rows))                                # so true / false do not alternate
    pd.DataFrame(rows).iloc[order].to_csv(game_dir / "game.csv", index=False)
    print(f"app/game: {len(rows)} photos")


if __name__ == "__main__":
    main()
