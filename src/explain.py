"""Explanation figures for S1 (Model lead).

attention_grid : cross-attention of one word over the 7x7 photo grid
saliency_grid  : gradient x input saliency of the sentence logit on the 7x7 grid
overlay        : draw either map on top of the photo
"""
import numpy as np
import torch
from PIL import Image


def _prep(batch, device):
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


@torch.no_grad()
def attention_grid(model, batch, device, word_index=None):
    """(B, 7, 7) attention maps. word_index: token to inspect (default: model's top word)."""
    model.eval()
    b = _prep(batch, device)
    sent, word, attn = model(b["input_ids"], b["attention_mask"], b["image"], return_attn=True)
    if word_index is None:
        word_index = word.masked_fill(b["attention_mask"] == 0, -1e9).argmax(1)
    elif isinstance(word_index, int):
        word_index = torch.full((len(sent),), word_index, device=device)
    rows = attn[torch.arange(len(sent)), word_index]          # (B, 49)
    return rows.reshape(-1, 7, 7).cpu().numpy(), word_index.cpu().numpy()


def saliency_grid(model, batch, device):
    """(B, 7, 7) |grad x input| of the sentence logit w.r.t. the 49 region features."""
    model.eval()
    b = _prep(batch, device)
    image = b["image"].clone().requires_grad_(True)
    sent, _ = model(b["input_ids"], b["attention_mask"], image)
    sent.sum().backward()
    sal = (image.grad * image).abs().sum(-1)                  # (B, 49)
    return sal.reshape(-1, 7, 7).detach().cpu().numpy()


def model_view(photo, resize=256, crop=224):
    """Crop the photo the way the feature extractor saw it: shorter side to 256, centre 224x224.
    The 7x7 grid covers only this crop, so the heat map must be drawn on it, not on the full photo."""
    w, h = photo.size
    scale = resize / min(w, h)
    photo = photo.resize((max(crop, round(w * scale)), max(crop, round(h * scale))), Image.BILINEAR)
    w, h = photo.size
    left, top = (w - crop) // 2, (h - crop) // 2
    return photo.crop((left, top, left + crop, top + crop))


def overlay(photo_path, grid, title, out_path=None):
    """Upsample a 7x7 grid to the model's 224x224 view of the photo and draw it as a heat map."""
    import matplotlib.pyplot as plt
    photo = model_view(Image.open(photo_path).convert("RGB"))
    g = (grid - grid.min()) / (grid.max() - grid.min() + 1e-8)
    heat = np.asarray(Image.fromarray((g * 255).astype(np.uint8)).resize(photo.size, Image.BICUBIC)) / 255.0
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(photo)
    ax.imshow(heat, cmap="jet", alpha=0.45)
    ax.set_title(title, fontsize=9)
    ax.axis("off")
    if out_path:
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    return fig
