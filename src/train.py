"""Training entry point: python -m src.train --config configs/example.yaml

Signatures and docstrings only. The training logic is written by the team.
"""


def load_config(path):
    """Read a YAML run config and return it as a dict."""
    raise NotImplementedError


def set_seed(seed):
    """Fix the Python, NumPy and torch seeds (13, 42 or 2026)."""
    raise NotImplementedError


def make_run_dir(config, runs_dir="runs"):
    """Create runs/{run_id}/ and copy the config there as config.yaml.

    Returns the path to the run folder.
    """
    raise NotImplementedError


def train(config):
    """Train one model on train, select on val, and save to runs/{run_id}/:
    config.yaml, checkpoint, log.

    Never touches the shifted test set (M-HalDetect).
    """
    raise NotImplementedError


def main():
    """Parse --config and call train()."""
    raise NotImplementedError


if __name__ == "__main__":
    main()
