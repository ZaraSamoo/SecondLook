"""SecondLook dashboard: live demo, results, model card.

    python app/app.py            # then open the printed local URL

Needs app/assets/{checkpoint.pt, vocab.json, final_model.json} (tools/export_demo_assets.py) and results/.
"""
import html
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import gradio as gr  # noqa: E402
import matplotlib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from src.explain import model_view  # noqa: E402
from src.infer import SecondLook  # noqa: E402

RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
COLOURS = {"read aloud": "#1a7f37", "warn": "#cf222e", "not sure": "#9a6700"}
LABELS = {"read aloud": "READ ALOUD", "warn": "WARN", "not sure": "NOT SURE"}

checker = SecondLook(ROOT / "app" / "assets")
checker.check(Image.new("RGB", (224, 224)), "a warm up sentence.")  # first call is slow; do it at start-up


# ------------------------------------------------------------------ demo tab ----
def heat_overlay(image, grid):
    """Draw a 7x7 attention grid on the 224x224 crop the model saw."""
    view = model_view(image.convert("RGB"))
    g = (grid - grid.min()) / (grid.max() - grid.min() + 1e-8)
    heat = np.asarray(Image.fromarray((g * 255).astype(np.uint8)).resize(view.size, Image.BICUBIC)) / 255.0
    coloured = Image.fromarray((matplotlib.colormaps["jet"](heat)[..., :3] * 255).astype(np.uint8))
    return Image.blend(view, coloured, 0.45).resize((448, 448), Image.BICUBIC)


def sentence_html(i, s):
    words = [html.escape(w) for w in s["words"]]
    if s["answer"] != "read aloud" and words:
        words[s["flagged_index"]] = f"<mark><b>{words[s['flagged_index']]}</b></mark>"
    colour = COLOURS[s["answer"]]
    unknown = (f"<div style='font-size:0.85em;color:#57606a'>Words the model does not know: "
               f"{html.escape(', '.join(s['unknown_words']))}</div>" if s["unknown_words"] else "")
    return (f"<div style='border-left:6px solid {colour};padding:8px 12px;margin:8px 0;background:#f6f8fa'>"
            f"<div><span style='background:{colour};color:white;padding:2px 8px;border-radius:4px;font-weight:bold'>"
            f"{LABELS[s['answer']]}</span> &nbsp; sentence {i} &middot; confidence {100 * s['confidence']:.0f}% "
            f"&middot; p(false) = {s['p_false']:.2f}</div>"
            f"<div style='margin-top:6px;font-size:1.1em'>{' '.join(words)}</div>"
            f"<div style='margin-top:4px'>{html.escape(s['advice'])}</div>{unknown}</div>")


def spoken_summary(sentences):
    parts = []
    for i, s in enumerate(sentences, 1):
        if s["answer"] == "read aloud":
            parts.append(f"Sentence {i}: {s['sentence']}")
        elif s["answer"] == "warn":
            parts.append(f"Sentence {i}: warning, the word {s['flagged_word']} may not match the photo.")
        else:
            parts.append(f"Sentence {i}: not sure, ask someone to check it.")
    return "\n".join(parts)


def run_check(image, description):
    if image is None:
        return "<p>Please upload a photo.</p>", None, "", ""
    if not description or not description.strip():
        return "<p>Please type or paste a description of the photo.</p>", None, "", ""
    result = checker.check(image, description)
    sentences = result["sentences"]
    if not sentences:
        return "<p>No words found in the description.</p>", None, "", ""
    worst = max(sentences, key=lambda s: s["p_false"])
    heat = heat_overlay(image, worst["attention"]) if worst["attention"] is not None else None
    counts = {a: sum(s["answer"] == a for s in sentences) for a in LABELS}
    header = (f"<p><b>{len(sentences)} sentence(s):</b> {counts['read aloud']} read aloud, {counts['warn']} warn, "
              f"{counts['not sure']} not sure &middot; {result['latency_ms']:.0f} ms</p>")
    caption = (f"Where the model looked for \"{worst['flagged_word']}\" (sentence "
               f"{sentences.index(worst) + 1}, the most suspicious one)")
    return header + "".join(sentence_html(i, s) for i, s in enumerate(sentences, 1)), heat, caption, \
        spoken_summary(sentences)


# --------------------------------------------------------------- results tab ----
def read_csv(name):
    path = RESULTS / name
    return pd.read_csv(path, keep_default_na=False) if path.exists() else None


def figure(name):
    path = FIGURES / name
    return str(path) if path.exists() else None


def targets_table():
    tests = read_csv("test_numbers.csv")
    t = dict(zip(tests.metric, tests.value)) if tests is not None else {}
    eff = read_csv("efficiency.csv")
    final = eff[eff.design == "S1_noisedrop_eff (final)"].iloc[0] if eff is not None else None

    def num(key):
        try:
            return float(t[key])
        except (KeyError, ValueError):
            return None

    rows = [
        ("Recall on false captions (high-cost class)", ">= 0.90", num("val_recall_on_false"),
         num("test_recall_on_false"), lambda v: v >= 0.90),
        ("Macro F1 on the shifted test set", ">= 0.75", None, num("test_macro_f1"), lambda v: v >= 0.75),
        ("Parameters incl. frozen photo encoder", "<= 25M",
         None if final is None else float(final.params_with_encoder) / 1e6, None, lambda v: v <= 25),
        ("CPU latency per sample (ms)", "<= 100", None if final is None else float(final.end_to_end_ms), None,
         lambda v: v <= 100),
        ("Calibration error (ECE, after temperature)", "<= 0.10", num("ece_val_after"), num("ece_test_after"),
         lambda v: v <= 0.10),
    ]
    out = []
    for name, target, val, test, ok in rows:
        def cell(v):
            return "" if v is None else f"{v:.3f}  {'✅ met' if ok(v) else '❌ missed'}"
        out.append({"requirement": name, "target": target, "val / measured": cell(val), "shifted test": cell(test)})
    return pd.DataFrame(out)


def mhal_section():
    mhal = read_csv("mhal_test.csv")
    if mhal is None:
        return gr.Markdown("*M-HalDetect: not run yet. The official FOIL test file is the shifted test set.*")
    return gr.Dataframe(mhal, label="M-HalDetect validation split (run once on the frozen model)", wrap=True)


def model_card():
    path = ROOT / "app" / "MODEL_CARD.md"
    return path.read_text() if path.exists() else "Model card not written yet."


# -------------------------------------------------------------------- layout ----
with gr.Blocks(title="SecondLook", analytics_enabled=False) as demo:
    gr.Markdown("# SecondLook\nChecks an AI-written photo description sentence by sentence for false claims, "
                "for blind and low-vision users. Each sentence gets **read aloud**, **warn** or **not sure**.")
    with gr.Tab("Check a description"):
        with gr.Row():
            with gr.Column():
                photo = gr.Image(type="pil", label="Photo", sources=["upload", "clipboard"])
                text = gr.Textbox(label="Description of the photo (one or more sentences)", lines=4,
                                  placeholder="A dog is sitting on a bench. A red bus is parked behind it.")
                button = gr.Button("Check", variant="primary")
                gr.Markdown("The model checks **object words only** (dog, bench, bus...). It does not check colours, "
                            "counts or positions. Photos are processed in memory and not stored.")
            with gr.Column():
                verdicts = gr.HTML()
                spoken = gr.Textbox(label="Plain-text summary (for screen readers)", lines=4)
                heat = gr.Image(label="Heat map", type="pil")
                heat_caption = gr.Markdown()
        button.click(run_check, [photo, text], [verdicts, heat, heat_caption, spoken])

    with gr.Tab("Results"):
        gr.Markdown("## Targets from the brief\nMissing a target is explained in the report with data. "
                    "In-distribution numbers come from validation, which also chose the final model.")
        gr.Dataframe(targets_table(), wrap=True)
        gr.Markdown("## Ablations (validation macro F1, mean ± std over seeds)")
        ablation = read_csv("ablation_table.csv")
        if ablation is not None:
            gr.Dataframe(ablation, wrap=True)
        gr.Markdown("## Efficiency: accuracy against latency and size (dominated designs marked x)")
        with gr.Row():
            gr.Image(figure("pareto_latency.png"), label="F1 vs latency", show_label=True)
            gr.Image(figure("pareto_size.png"), label="F1 vs size", show_label=True)
        quant = read_csv("quantization.csv")
        if quant is not None:
            gr.Dataframe(quant, label="Final model: FP32 vs INT8 dynamic quantization", wrap=True)
        gr.Markdown("## Robustness: stress tests on the final model")
        gr.Image(figure("stress_tests.png"), label="Macro F1 under perturbations")
        stress = read_csv("stress_tests.csv")
        if stress is not None:
            gr.Dataframe(stress, wrap=True)
        shortcut = read_csv("shortcut_checks.csv")
        if shortcut is not None:
            gr.Dataframe(shortcut, label="Shortcut checks on validation (macro F1)", wrap=True)
        gr.Markdown("## Calibration and rejection")
        with gr.Row():
            gr.Image(figure("reliability.png"), label="Reliability diagram (test)")
            tests = read_csv("test_numbers.csv")
            if tests is not None:
                gr.Dataframe(tests, label="Final model: validation vs shifted test", wrap=True)
        gr.Markdown("## Failure cases (picked by fixed rules, one per root cause)")
        gallery = [(figure(f"failure_{c}.png"), f"Case {c}") for c in "ABCDEF" if figure(f"failure_{c}.png")]
        if gallery:
            gr.Gallery(gallery, columns=2, height="auto")
        gr.Markdown("## M-HalDetect (real AI-written descriptions)")
        mhal_section()

    with gr.Tab("Model card"):
        gr.Markdown(model_card())


if __name__ == "__main__":
    demo.launch()
