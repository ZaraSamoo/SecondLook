"""Model definitions for SecondLook (Model lead).

One class covers the LSTM family. The model name picks a recipe from SPECS:

    name  text encoder   how the photo is used
    T0    BiLSTM         not used (text-only shortcut check)
    I0    -              photo only (sanity check, caption not used)
    B0    plain RNN      mean photo vector joined to every word state
    B1    LSTM           same joined features
    B2    BiLSTM         same joined features         (ablation A1 baseline)
    S1    BiLSTM         cross-attention over 49 regions   (main model)

T1 and S3 (TinyBERT) are written by the Evaluation lead.

Every model returns, for a batch:
    sentence_logit: (B,)   one logit per caption, "is it false?"
    word_logits:    (B, T) one logit per token, "is this the wrong word?"
"""
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

SPECS = {
    "T0": dict(rnn="lstm", bidir=True, fusion="none"),
    "I0": dict(rnn=None, bidir=False, fusion="image_only"),
    "B0": dict(rnn="rnn", bidir=False, fusion="concat"),
    "B1": dict(rnn="lstm", bidir=False, fusion="concat"),
    "B2": dict(rnn="lstm", bidir=True, fusion="concat"),
    "S1": dict(rnn="lstm", bidir=True, fusion="cross"),
}

# Approximate parameters of the frozen image encoders (convolution part only).
# Report these too: the 25M budget should count the backbone, not just our head.
BACKBONE_PARAMS = {"efficientnet_b0": 4_007_548, "mobilenetv3_large": 2_971_952}


class SecondLookNet(nn.Module):
    def __init__(self, name, vocab_size, img_channels, hidden=256, emb_dim=128, dropout=0.3, heads=4):
        super().__init__()
        spec = SPECS[name]
        self.name, self.fusion, self.hidden = name, spec["fusion"], hidden
        self.drop = nn.Dropout(dropout)

        # Text encoder. A BiLSTM has two directions, so each gets hidden//2 units
        # and the output size is `hidden` for every model (keeps models comparable).
        if self.fusion != "image_only":
            self.embed = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
            rnn_cls = {"rnn": nn.RNN, "lstm": nn.LSTM}[spec["rnn"]]
            units = hidden // 2 if spec["bidir"] else hidden
            self.rnn = rnn_cls(emb_dim, units, batch_first=True, bidirectional=spec["bidir"])

        # Photo branch: 49 frozen region vectors (C channels) -> `hidden`.
        if self.fusion != "none":
            self.img_proj = nn.Sequential(
                nn.LayerNorm(img_channels), nn.Linear(img_channels, hidden), nn.ReLU(), nn.Dropout(dropout))

        if self.fusion == "concat":      # B0, B1, B2: join mean photo vector to each word state
            self.merge = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Dropout(dropout))
        if self.fusion == "cross":       # S1: each word looks at the 49 regions
            self.attn = nn.MultiheadAttention(hidden, heads, dropout=dropout, batch_first=True)
            self.norm = nn.LayerNorm(hidden)

        if self.fusion == "image_only":
            self.sent_head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
                                           nn.Linear(hidden, 1))
        else:
            # Sentence head sees mean-pool and max-pool of the word states.
            # Max-pool matters: the lie is ONE word, mean-pooling would dilute it.
            self.sent_head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
                                           nn.Linear(hidden, 1))
            self.word_head = nn.Linear(hidden, 1)

    def encode_text(self, input_ids, attention_mask):
        x = self.drop(self.embed(input_ids))
        lengths = attention_mask.sum(1).clamp(min=1).cpu()
        # Packing stops the backward LSTM from starting inside the padding.
        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.rnn(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=input_ids.size(1))
        return out

    def forward(self, input_ids, attention_mask, image, return_attn=False):
        mask = attention_mask.bool()
        attn_w = None

        if self.fusion == "image_only":
            sent = self.sent_head(self.img_proj(image).mean(1)).squeeze(-1)
            word = torch.zeros(input_ids.shape, device=input_ids.device)  # keeps the interface
        else:
            tokens = self.encode_text(input_ids, attention_mask)           # (B, T, H)
            if self.fusion == "none":
                fused = tokens
            elif self.fusion == "concat":
                img = self.img_proj(image).mean(1, keepdim=True).expand(-1, tokens.size(1), -1)
                fused = self.merge(torch.cat([tokens, img], dim=-1))
            else:  # cross-attention: queries = words, keys/values = 49 photo regions
                img = self.img_proj(image)                                 # (B, 49, H)
                attended, attn_w = self.attn(tokens, img, img, need_weights=True)  # attn_w: (B, T, 49)
                fused = self.norm(tokens + self.drop(attended))            # residual + LayerNorm

            m = mask.unsqueeze(-1).float()
            mean = (fused * m).sum(1) / m.sum(1).clamp(min=1)
            mx = fused.masked_fill(~mask.unsqueeze(-1), -1e4).max(1).values
            sent = self.sent_head(torch.cat([mean, mx], dim=-1)).squeeze(-1)
            word = self.word_head(self.drop(fused)).squeeze(-1)            # (B, T)

        return (sent, word, attn_w) if return_attn else (sent, word)


def build_model(config):
    """Return the torch.nn.Module named by config["model"]["name"]."""
    from src.data import CHANNELS, get_vocab
    m = config["model"]
    name = m["name"]
    if name not in SPECS:
        raise NotImplementedError(f"{name} is not in models.py (TinyBERT models T1/S3 are the Evaluation lead's).")
    vocab_size = m.get("vocab_size") or len(get_vocab(config))
    channels = CHANNELS[config["features"]["encoder"]]
    dropout = m.get("dropout")
    return SecondLookNet(
        name, vocab_size, channels,
        hidden=m.get("hidden_size") or 256,
        emb_dim=m.get("emb_dim") or 128,
        dropout=0.3 if dropout is None else dropout,
        heads=m.get("heads") or 4,
    )


def count_parameters(model):
    """Trainable parameters of our model (the frozen photo encoder is not included)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_with_backbone(model, encoder):
    """Trainable parameters + frozen photo encoder, for the 25M budget check."""
    return count_parameters(model) + BACKBONE_PARAMS.get(encoder, 0)
