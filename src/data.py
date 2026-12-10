from pathlib import Path
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

SPLIT_COLUMNS = ["image_id", "caption", "label", "wrong_word", "wrong_index"]
SPLIT_NAMES = ("train", "val", "test")
CHANNELS = {"efficientnet_b0": 1280, "mobilenetv3_large": 960, "mobilenet_v3": 576}
IGNORE = -100
PAD, UNK = 0, 1
MAX_LEN = 60


def load_split(split, splits_dir="data/splits"):
    df = pd.read_csv(Path(splits_dir) / f"{split}.csv", dtype={"image_id": str}, keep_default_na=False)
    missing = [c for c in SPLIT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{split}.csv is missing columns {missing}")
    df = df[SPLIT_COLUMNS].copy()
    df["image_id"] = df["image_id"].astype(str)
    df["caption"] = df["caption"].astype(str)
    df["label"] = pd.to_numeric(df["label"]).astype(int)
    df["wrong_word"] = df["wrong_word"].astype(str)
    df["wrong_index"] = pd.to_numeric(df["wrong_index"], errors="coerce").fillna(-1).astype(int)
    return df.reset_index(drop=True)


def save_split(df, split, splits_dir="data/splits"):
    missing = [c for c in SPLIT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns {missing}")
    Path(splits_dir).mkdir(parents=True, exist_ok=True)
    df[SPLIT_COLUMNS].to_csv(Path(splits_dir) / f"{split}.csv", index=False)


def check_no_image_overlap(splits):
    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared = set(splits[a].image_id.astype(str)) & set(splits[b].image_id.astype(str))
            if shared:
                raise ValueError(f"{len(shared)} image_ids appear in both {a} and {b}")


def features_path(encoder, split, features_dir="features"):
    folder = Path(features_dir) / encoder
    return folder / f"{split}.npy", folder / f"{split}_index.csv"


def save_features(features, image_ids, encoder, split, features_dir="features"):
    features = np.asarray(features)
    assert features.ndim == 3 and features.shape[1] == 49, f"expected (N, 49, C), got {features.shape}"
    assert features.dtype == np.float16, f"expected float16, got {features.dtype}"
    if encoder in CHANNELS:
        assert features.shape[2] == CHANNELS[encoder], f"{encoder} needs {CHANNELS[encoder]} channels"
    image_ids = [str(i) for i in image_ids]
    assert len(image_ids) == len(features), "image_ids and features differ in length"
    assert len(set(image_ids)) == len(image_ids), "duplicate image_ids"
    assert np.isfinite(features.astype(np.float32)).all(), "features contain NaN or inf"
    npy, index = features_path(encoder, split, features_dir)
    npy.parent.mkdir(parents=True, exist_ok=True)
    temp = npy.with_name(npy.name + ".tmp")
    with open(temp, "wb") as handle:
        np.save(handle, features)
    os.replace(temp, npy)
    pd.DataFrame({"row": range(len(image_ids)), "image_id": image_ids}).to_csv(index, index=False)
    return npy, index


def load_features(encoder, split, features_dir="features", mmap_mode=None):
    npy, index = features_path(encoder, split, features_dir)
    features = np.load(npy, mmap_mode=mmap_mode)
    frame = pd.read_csv(index, dtype={"image_id": str})
    return features, dict(zip(frame.image_id.astype(str), frame.row.astype(int)))


def build_vocab(train_df, min_freq=2):
    counts = {}
    for caption in train_df.caption:
        for word in caption.split():
            counts[word] = counts.get(word, 0) + 1
    vocab = {"<pad>": PAD, "<unk>": UNK}
    for word, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        if count >= min_freq:
            vocab[word] = len(vocab)
    return vocab


def get_vocab(config):
    splits_dir = config.get("data", {}).get("splits_dir", "data/splits")
    return build_vocab(load_split("train", splits_dir))


class SecondLookDataset(Dataset):
    def __init__(self, df, features, rows, vocab, max_len=MAX_LEN):
        self.df = df.reset_index(drop=True)
        self.features = features
        self.max_len = max_len
        missing = [i for i in self.df.image_id.unique() if i not in rows]
        if missing:
            raise ValueError(f"{len(missing)} image_ids have no features, e.g. {missing[:3]}")
        self.feature_rows = np.array([rows[i] for i in self.df.image_id], dtype=np.int64)
        n = len(self.df)
        self.input_ids = torch.zeros(n, max_len, dtype=torch.long)
        self.attention_mask = torch.zeros(n, max_len, dtype=torch.long)
        self.word_labels = torch.full((n, max_len), IGNORE, dtype=torch.long)
        self.wrong_index = torch.full((n,), IGNORE, dtype=torch.long)
        self.labels = torch.tensor(self.df.label.to_numpy(), dtype=torch.long)
        for i, row in enumerate(self.df.itertuples()):
            words = row.caption.split()[:max_len]
            if not words:
                continue
            self.input_ids[i, : len(words)] = torch.tensor([vocab.get(w, UNK) for w in words])
            self.attention_mask[i, : len(words)] = 1
            if row.label == 1:
                start = int(row.wrong_index)
                if start < 0 or start >= len(words):
                    raise ValueError(f"row {i}: invalid wrong_index {start}")
                end = min(start + max(len(row.wrong_word.split()), 1), len(words))
                self.word_labels[i, : len(words)] = 0
                self.word_labels[i, start:end] = 1
                self.wrong_index[i] = start

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        return {
            "id": i,
            "caption": self.df.caption.iloc[i],
            "image": torch.from_numpy(np.asarray(self.features[self.feature_rows[i]], dtype=np.float32)),
            "input_ids": self.input_ids[i],
            "attention_mask": self.attention_mask[i],
            "label": self.labels[i],
            "wrong_index": self.wrong_index[i],
            "word_labels": self.word_labels[i],
        }


def build_dataloader(config, split):
    splits_dir = config.get("data", {}).get("splits_dir", "data/splits")
    encoder = config["features"]["encoder"]
    features_dir = config["features"].get("dir", "features")
    df = load_split(split, splits_dir)
    vocab = get_vocab(config)
    features, rows = load_features(encoder, split, features_dir)
    dataset = SecondLookDataset(df, features, rows, vocab, int(config.get("data", {}).get("max_len") or MAX_LEN))
    batch_size = config.get("train", {}).get("batch_size") or 64
    generator = torch.Generator().manual_seed(int(config.get("seed", 0)))
    return DataLoader(dataset, batch_size=int(batch_size), shuffle=(split == "train"), generator=generator)
