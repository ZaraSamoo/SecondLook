"""Evaluation on FOIL-COCO val / in-distribution test:
python -m src.evaluate --run runs/{run_id} --split val

Signatures and docstrings only.
"""

PRED_COLUMNS = ["id", "label", "p_false", "word_scores", "wrong_index"]
RUNS_CSV = "results/runs.csv"


def predict(run_dir, split):
    """Load the checkpoint in run_dir and predict on a split.

    Returns:
        DataFrame with PRED_COLUMNS: id, label (gold), p_false (float),
        word_scores (per-token scores, serialised as a string), wrong_index
        (predicted token index).
    """
    raise NotImplementedError


def save_predictions(preds, run_dir, split):
    """Write runs/{run_id}/preds_{split}.csv with exactly PRED_COLUMNS."""
    raise NotImplementedError


def decide(p_false, thresholds):
    """Map p_false to "read aloud", "warn" or "not sure" using thresholds chosen on val."""
    raise NotImplementedError


def compute_metrics(preds):
    """Return a dict of metrics for one prediction DataFrame."""
    raise NotImplementedError


def measure_latency(run_dir, n_samples=100):
    """Return mean milliseconds per sample (budget: <= 100 ms)."""
    raise NotImplementedError


def append_run_row(row, path=RUNS_CSV):
    """Append one row per run to results/runs.csv (run_id, config, seed, metrics...)."""
    raise NotImplementedError


def main():
    """Parse --run and --split, predict, save predictions and append the results row."""
    raise NotImplementedError


if __name__ == "__main__":
    main()
