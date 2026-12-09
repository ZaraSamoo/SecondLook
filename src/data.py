"""Data loading and I/O for the agreed file formats (see CLAUDE.md).

Signatures and docstrings only. The team writes the bodies.
"""

SPLIT_COLUMNS = ["image_id", "caption", "label", "wrong_word", "wrong_index"]


def load_split(split, splits_dir="data/splits"):
    """Read data/splits/{split}.csv.

    Args:
        split: "train", "val" or "test".
        splits_dir: folder holding the split CSVs.

    Returns:
        pandas.DataFrame with columns SPLIT_COLUMNS:
            image_id (str), caption (str), label (int, 1 = contains a false claim),
            wrong_word (str or empty), wrong_index (int token index, -1 if none).
    """
    raise NotImplementedError


def save_split(df, split, splits_dir="data/splits"):
    """Write a split DataFrame to data/splits/{split}.csv with exactly SPLIT_COLUMNS.

    Splits are made BY IMAGE: no image_id may appear in two splits.
    """
    raise NotImplementedError


def check_no_image_overlap(splits):
    """Check that the given split DataFrames share no image_id.

    Args:
        splits: dict mapping split name to DataFrame.

    Raises:
        ValueError if any image_id appears in more than one split.
    """
    raise NotImplementedError


def features_path(encoder, split, features_dir="features"):
    """Return the paths (npy_path, index_csv_path) for features/{encoder}/{split}.npy
    and its index CSV."""
    raise NotImplementedError


def save_features(features, image_ids, encoder, split, features_dir="features"):
    """Save frozen image features once.

    Args:
        features: array of shape (N, 49, channels), stored as float16.
        image_ids: list of N image ids, written to the index CSV in row order.
        encoder: "efficientnet_b0" or "mobilenetv3_large".
        split: "train", "val" or "test".
    """
    raise NotImplementedError


def load_features(encoder, split, features_dir="features"):
    """Load features/{encoder}/{split}.npy and its index CSV.

    Returns:
        (features, image_id_to_row): float16 array (N, 49, channels) and a dict
        mapping image_id to its row in the array.
    """
    raise NotImplementedError


def build_dataloader(config, split):
    """Build a torch DataLoader for one split from a run config.

    Each item pairs a caption (and its word labels) with the image's 7x7 feature grid.
    """
    raise NotImplementedError
