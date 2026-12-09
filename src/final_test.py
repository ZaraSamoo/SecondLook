"""Shifted test on M-HalDetect (validation split). Run ONCE, after the model freeze
(Saturday 12 December, 11 pm). Never train or tune on it.

Signatures and docstrings only.
"""


def load_mhal_detect(split):
    """Load M-HalDetect (Hugging Face: MM-Hallu/mhal-detect) for one split."""
    raise NotImplementedError


def map_labels(example):
    """Map one M-HalDetect example to the SPLIT_COLUMNS format of src/data.py.

    The mapping is written and tested on the M-HalDetect TRAIN split only.
    """
    raise NotImplementedError


def run_final_test(run_dirs):
    """Evaluate each frozen run on the M-HalDetect validation split once,
    save runs/{run_id}/preds_shifted.csv and append rows to results/runs.csv."""
    raise NotImplementedError


def main():
    """Parse the frozen run folders and call run_final_test()."""
    raise NotImplementedError


if __name__ == "__main__":
    main()
