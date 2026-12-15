"""Two wrong words in one sentence: does the frozen model warn, and does it flag both words?

    python tools/multi_error_test.py

FOIL-COCO always plants exactly one wrong word, so this is outside what the model was trained on.
Hand-written cases on the "Your turn" game photos (app/game, from the validation split; never test).
Each case has 4 versions: true / first word wrong / second word wrong / both wrong.
A word counts as flagged when its word score is >= 0.5. Wrong words come from FOIL's object list.
Small sample (5 photos, 20 sentences): a sanity check for the Limitations section, not a benchmark.

-> results/multi_error.csv, plus a summary printed at the end
"""
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.infer import SecondLook  # noqa: E402

# photo, true sentence, (true word 1 -> wrong word 1), (true word 2 -> wrong word 2)
CASES = [
    ("02.jpg", "a chair next to a table with a vase on it", ("chair", "couch"), ("vase", "bottle")),
    ("04.jpg", "a dog sleeping on a bed", ("dog", "cat"), ("bed", "couch")),
    ("06.jpg", "a woman standing near a cake on a table", ("cake", "pizza"), ("table", "bench")),
    ("07.jpg", "a woman holds an umbrella near a car", ("umbrella", "kite"), ("car", "bus")),
    ("03.jpg", "a zebra standing on the grass next to another zebra", ("zebra", "horse"), ("zebra", "cow")),
]


def swap(sentence, old, new, nth):
    """Replace the nth occurrence (0-based) of the word `old`."""
    words, seen = sentence.split(), -1
    for i, w in enumerate(words):
        if w == old:
            seen += 1
            if seen == nth:
                words[i] = new
                return " ".join(words)
    raise ValueError(f"{old!r} #{nth} not in {sentence!r}")


def versions(true, a, b):
    nth_b = 1 if a[0] == b[0] else 0               # same word twice (zebra ... zebra): swap the second one
    one = swap(true, *a, 0)
    two = swap(true, *b, nth_b)
    both = swap(one, *b, nth_b - 1 if a[0] == b[0] else 0)
    return [("true", true, []), ("first wrong", one, [a[1]]), ("second wrong", two, [b[1]]),
            ("both wrong", both, [a[1], b[1]])]


def main():
    sl = SecondLook(ROOT / "app" / "assets")
    rows = []
    for photo, true, a, b in CASES:
        feats = sl.photo_features(Image.open(ROOT / "app" / "game" / photo))
        for kind, sentence, wrong in versions(true, a, b):
            r = sl.check_sentence(feats, sentence)
            scores = dict(zip(r["words"], r["word_scores"]))
            flagged = [w for w, s in zip(r["words"], r["word_scores"]) if s >= 0.5]
            rows.append({"photo": photo, "kind": kind, "sentence": sentence, "answer": r["answer"],
                         "p_false": round(r["p_false"], 3), "wrong_words": " ".join(wrong),
                         "wrong_scores": " ".join(f"{scores.get(w, 0):.2f}" for w in wrong),
                         "n_wrong_flagged": sum(scores.get(w, 0) >= 0.5 for w in wrong),
                         "flagged": " ".join(flagged)})
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "multi_error.csv", index=False)
    print(df[["photo", "kind", "answer", "p_false", "wrong_words", "wrong_scores", "flagged"]].to_string(index=False))

    print("\nsummary (per kind of sentence):")
    for kind, g in df.groupby("kind", sort=False):
        n_wrong = len(g.wrong_words.iloc[0].split())
        line = f"  {kind:13s} warned {(g.answer == 'warn').sum()}/{len(g)}"
        if n_wrong:
            line += f", wrong words flagged {g.n_wrong_flagged.sum()}/{n_wrong * len(g)}"
        if n_wrong == 2:
            line += f", both flagged {(g.n_wrong_flagged == 2).sum()}/{len(g)}"
        print(line)


if __name__ == "__main__":
    main()
