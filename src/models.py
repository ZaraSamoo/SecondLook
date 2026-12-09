"""Model definitions: T0/T1 (text only), I0 (photo only), B0 RNN, B1 LSTM,
B2 BiLSTM with joined features, S1 BiLSTM + cross-attention,
S3 TinyBERT + cross-attention (see CLAUDE.md).

Signatures and docstrings only. The models are written by the team.
"""


def build_model(config):
    """Return the torch.nn.Module named by config["model"]["name"].

    Every model returns, for a batch:
        sentence_logit: shape (B,), one logit per caption (is it false?).
        word_logits: shape (B, T), one logit per token (is this the wrong word?).
    """
    raise NotImplementedError


def count_parameters(model):
    """Return the number of trainable parameters (budget: <= 25M)."""
    raise NotImplementedError
