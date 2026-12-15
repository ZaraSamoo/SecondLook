"""Inference for the demo: photo + description -> one answer per sentence.

    from src.infer import SecondLook
    sl = SecondLook("app/assets")                 # checkpoint.pt, vocab.json, final_model.json
    result = sl.check(Image.open("photo.jpg"), "A dog sits on a bench. A cat sleeps on the grass.")

Every step copies the training pipeline exactly:
- captions: NFKC, curly quotes to straight, lowercase, words = [a-z0-9]+('[a-z0-9]+)* (data notebook, step 5)
- photo: torchvision EfficientNet-B0 IMAGENET1K_V1 transforms (resize 256, centre crop 224, ImageNet mean/std),
  .features -> (1280, 7, 7) -> 49 x 1280, stored as float16 like the saved features (data notebook, step 14)
- answer: p_false = sigmoid(logit / T); "warn" if p_false >= t_flag, "read aloud" if p_false <= t_pass,
  otherwise "not sure". T, t_pass and t_flag were fitted on val (results/FINAL_MODEL.json).
"""
import json
import re
import time
import unicodedata
from pathlib import Path

import numpy as np
import torch

from src.models import build_model

PAD, UNK = 0, 1
WORD = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)*")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")


def normalise(text):
    """Caption cleaning used for the training data."""
    text = unicodedata.normalize("NFKC", str(text)).replace("’", "'").replace("‘", "'")
    return WORD.findall(text.lower())


def split_sentences(description):
    """Split a description into sentences on . ! ? or line breaks; drop pieces with no words."""
    parts = [p.strip() for p in SENTENCE_END.split(description.strip())]
    return [p for p in parts if normalise(p)]


def advice(answer, word):
    if answer == "warn":
        return f'Warning: "{word}" may not match the photo. Check this sentence before trusting it.'
    if answer == "not sure":
        return "Not sure about this sentence. Ask someone to check it."
    return "Read aloud: this sentence matches the photo."


class SecondLook:
    def __init__(self, assets="app/assets", device="cpu"):
        assets = Path(assets)
        self.device = torch.device(device)
        ck = torch.load(assets / "checkpoint.pt", map_location="cpu")
        self.config = ck["config"]
        self.vocab = json.loads((assets / "vocab.json").read_text())
        info = json.loads((assets / "final_model.json").read_text())
        self.temperature, self.t_pass, self.t_flag = info["temperature"], info["t_pass"], info["t_flag"]
        self.run_id = info.get("run_id", self.config.get("run_id"))
        self.config["model"]["vocab_size"] = len(self.vocab)
        self.model = build_model(self.config)
        self.model.load_state_dict(ck["model"])
        self.model.to(self.device).eval()
        self.max_len = int(self.config["data"].get("max_len") or 60)
        self._load_encoder(self.config["features"]["encoder"])

    def _load_encoder(self, name):
        import torchvision
        specs = {"efficientnet_b0": ("efficientnet_b0", "EfficientNet_B0_Weights"),
                 "mobilenetv3_large": ("mobilenet_v3_large", "MobileNet_V3_Large_Weights")}
        fn_name, weights_name = specs[name]
        weights = getattr(torchvision.models, weights_name).IMAGENET1K_V1
        self.encoder = getattr(torchvision.models, fn_name)(weights=weights).features.to(self.device).eval()
        self.transform = weights.transforms()

    @torch.no_grad()
    def photo_features(self, image):
        """PIL image -> (1, 49, C) float32, rounded through float16 like the saved training features."""
        x = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        maps = self.encoder(x)
        return maps.flatten(2).transpose(1, 2).half().float()

    def encode(self, words):
        words = words[: self.max_len]
        ids = torch.zeros(1, self.max_len, dtype=torch.long)
        mask = torch.zeros(1, self.max_len, dtype=torch.long)
        ids[0, : len(words)] = torch.tensor([self.vocab.get(w, UNK) for w in words])
        mask[0, : len(words)] = 1
        return ids.to(self.device), mask.to(self.device), words

    def answer(self, p):
        return "warn" if p >= self.t_flag else ("read aloud" if p <= self.t_pass else "not sure")

    @torch.no_grad()
    def check_sentence(self, image_features, sentence):
        ids, mask, words = self.encode(normalise(sentence))
        out = self.model(ids, mask, image_features, return_attn=True)
        sent, word = out[0], out[1]
        attn = out[2] if len(out) > 2 else None
        p = float(torch.sigmoid(sent[0] / self.temperature))
        scores = torch.sigmoid(word[0, : len(words)]).tolist()
        flagged = int(np.argmax(scores)) if scores else 0
        answer = self.answer(p)
        confidence = p if answer == "warn" else (1 - p if answer == "read aloud" else max(p, 1 - p))
        grids = attn[0, : len(words)].reshape(-1, 7, 7).cpu().numpy() if attn is not None and words else None
        grid = grids[flagged] if grids is not None else None
        return {"sentence": sentence, "words": words, "p_false": p, "answer": answer, "confidence": confidence,
                "flagged_index": flagged, "flagged_word": words[flagged] if words else "",
                "word_scores": scores, "unknown_words": [w for w in words if w not in self.vocab],
                "advice": advice(answer, words[flagged] if words else ""), "attention": grid,
                "attention_words": grids}

    def check(self, image, description):
        """Check every sentence of `description` against `image`. Returns a dict with one entry per sentence."""
        start = time.perf_counter()
        features = self.photo_features(image)
        sentences = [self.check_sentence(features, s) for s in split_sentences(description)]
        return {"sentences": sentences, "latency_ms": 1000 * (time.perf_counter() - start), "run_id": self.run_id}
