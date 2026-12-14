"""Tiny fake dataset with the REAL file formats, so code can be tested without the real data.
The object word in each caption is predictable from the photo features, so S1 should learn it
and a text-only model should stay near 50%.

    python tools/make_fake_data.py --out /tmp/fake
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import data  # noqa: E402

OBJECTS = ["dog", "cat", "horse", "bus", "pizza", "bed"]
PLACES = ["grass", "street", "table", "beach"]


def make(out, n_images=(400, 60, 80), channels=1280, seed=0):
    rng = np.random.default_rng(seed)
    out = Path(out)
    for split, n in zip(["train", "val", "test"], n_images):
        rows, feats, ids = [], [], []
        for i in range(n):
            image_id = f"{split}{i}"
            k = int(rng.integers(len(OBJECTS)))
            place = PLACES[int(rng.integers(len(PLACES)))]
            wrong = OBJECTS[(k + 1 + int(rng.integers(len(OBJECTS) - 1))) % len(OBJECTS)]
            for obj, label in [(OBJECTS[k], 0), (wrong, 1)]:
                rows.append({"image_id": image_id, "caption": f"a {obj} sitting on the {place}", "label": label,
                             "wrong_word": obj if label else "", "wrong_index": 1 if label else -1})
            f = rng.normal(0, 0.1, (49, channels)).astype(np.float32)
            f[:, k] += 2.0
            feats.append(f.astype(np.float16))
            ids.append(image_id)
        data.save_split(pd.DataFrame(rows), split, out / "splits")
        data.save_features(np.stack(feats), ids, "efficientnet_b0", split, out / "features")
    print("fake data written to", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/fake")
    make(ap.parse_args().out)
