"""Shifted test on M-HalDetect (validation split). Run ONCE, after the model freeze
(Saturday 12 December, 11 pm). Never train or tune on it.

STATUS: optional and NOT RUN. The team has not decided to use M-HalDetect (see docs/DASHBOARD_TODO.md,
Job 2). The functions below are the agreed plan; each one stops with a clear message until written.
"""
NOT_RUN = "M-HalDetect is optional and not run yet (docs/DASHBOARD_TODO.md, Job 2)."


def load_mhal_detect(split):
    """Load M-HalDetect (Hugging Face: MM-Hallu/mhal-detect) for one split."""
    raise NotImplementedError(NOT_RUN)


def map_labels(example):
    """Map one M-HalDetect example to the SPLIT_COLUMNS format of src/data.py.

    The mapping is written and tested on the M-HalDetect TRAIN split only.
    """
    raise NotImplementedError(NOT_RUN)


def run_final_test(run_dirs):
    """Evaluate each frozen run on the M-HalDetect validation split once,
    save runs/{run_id}/preds_shifted.csv and append rows to results/runs.csv."""
    raise NotImplementedError(NOT_RUN)


def main():
    """Parse the frozen run folders and call run_final_test()."""
    print(NOT_RUN)


if __name__ == "__main__":
    main()
