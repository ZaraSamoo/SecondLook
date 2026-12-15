"""SecondLook dashboard: live demo, results, model card.

    python app/app.py            # then open the printed local URL

Needs app/assets/{checkpoint.pt, vocab.json, final_model.json} (tools/export_demo_assets.py) and results/.
Optional: put a few .jpg/.png photos in app/examples/ to get clickable example photos.
"""
import html
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from PIL import Image  # noqa: E402

from src.explain import model_view  # noqa: E402
from src.infer import SecondLook  # noqa: E402

RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
EXAMPLES = ROOT / "app" / "examples"

# palette: burgundy wine, soft cream, deep black
WINE, CREAM, INK = "#5B0F18", "#F8F1E7", "#0B0B0B"
ICON = {"read aloud": "✓", "warn": "!", "not sure": "?"}
HEAT = LinearSegmentedColormap.from_list("wine", [CREAM, "#B23A48", WINE, INK])

checker = SecondLook(ROOT / "app" / "assets")
checker.check(Image.new("RGB", (224, 224)), "a warm up sentence.")  # first call is slow; do it at start-up


# ------------------------------------------------------------------ demo tab ----
def heat_overlay(image, grid):
    """Draw a 7x7 attention grid on the 224x224 crop the model saw."""
    view = model_view(image.convert("RGB"))
    g = (grid - grid.min()) / (grid.max() - grid.min() + 1e-8)
    heat = np.asarray(Image.fromarray((g * 255).astype(np.uint8)).resize(view.size, Image.BICUBIC)) / 255.0
    coloured = Image.fromarray((HEAT(heat)[..., :3] * 255).astype(np.uint8))
    return Image.blend(view, coloured, 0.5).resize((448, 448), Image.BICUBIC)


def tiles_html(sentences, ms):
    counts = {a: sum(s["answer"] == a for s in sentences) for a in ICON}
    tile = lambda cls, n, label: (f"<div class='sl-tile {cls}'><div class='sl-n'>{n}</div>"
                                  f"<div class='sl-l'>{label}</div></div>")
    return ("<div class='sl-tiles'>" + tile("ok", counts["read aloud"], "read aloud")
            + tile("warn", counts["warn"], "warn") + tile("unsure", counts["not sure"], "not sure")
            + tile("time", f"{ms:.0f}", "ms") + "</div>")


def sentence_card(i, s, active=False):
    words = [html.escape(w) for w in s["words"]]
    if s["answer"] != "read aloud" and words:
        words[s["flagged_index"]] = f"<mark>{words[s['flagged_index']]}</mark>"
    cls = {"read aloud": "ok", "warn": "warn", "not sure": "unsure"}[s["answer"]]
    unknown = (f"<div class='sl-unk'>unknown words: {html.escape(', '.join(s['unknown_words']))}</div>"
               if s["unknown_words"] else "")
    return (f"<div class='sl-card {cls}{' active' if active else ''}'>"
            f"<div class='sl-chip'>{ICON[s['answer']]} {s['answer'].upper()}</div>"
            f"<div class='sl-conf'>{100 * s['confidence']:.0f}%</div>"
            f"<div class='sl-text'><span class='sl-idx'>{i}</span>{' '.join(words)}</div>{unknown}</div>")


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


def word_choices(s):
    return [(f"{w}  {100 * p:.0f}%", j) for j, (w, p) in enumerate(zip(s["words"], s["word_scores"]))]


def show_word(state, si, wi):
    """Heat map for word `wi` of sentence `si`."""
    if not state or si is None or wi is None:
        return None
    s = state["sentences"][si]
    grids = s.get("attention_words")
    if grids is None or wi >= len(grids):
        return None
    return heat_overlay(state["image"], grids[wi])


def show_sentence(state, si):
    if not state or si is None:
        return gr.update(), gr.update(), None
    s = state["sentences"][si]
    cards = "".join(sentence_card(i, x, i - 1 == si) for i, x in enumerate(state["sentences"], 1))
    wi = s["flagged_index"] if s["words"] else None
    return cards, gr.update(choices=word_choices(s), value=wi), show_word(state, si, wi)


def run_check(image, description):
    empty = (None, "", "", gr.update(choices=[], value=None), gr.update(choices=[], value=None), None, "")
    if image is None:
        return (None, "<div class='sl-empty'>Add a photo.</div>", *empty[2:])
    if not description or not description.strip():
        return (None, "<div class='sl-empty'>Add a description.</div>", *empty[2:])
    result = checker.check(image, description)
    sentences = result["sentences"]
    if not sentences:
        return (None, "<div class='sl-empty'>No words found.</div>", *empty[2:])
    state = {"image": image, "sentences": sentences}
    si = max(range(len(sentences)), key=lambda k: sentences[k]["p_false"])  # most suspicious first
    s = sentences[si]
    cards = "".join(sentence_card(i, x, i - 1 == si) for i, x in enumerate(sentences, 1))
    sent_choices = [(f"{i}. {x['sentence'][:40]}{'…' if len(x['sentence']) > 40 else ''}", i - 1)
                    for i, x in enumerate(sentences, 1)]
    wi = s["flagged_index"]
    return (state, tiles_html(sentences, result["latency_ms"]), cards,
            gr.update(choices=sent_choices, value=si), gr.update(choices=word_choices(s), value=wi),
            show_word(state, si, wi), spoken_summary(sentences))


# --------------------------------------------------------------- results tab ----
def read_csv(name):
    path = RESULTS / name
    return pd.read_csv(path, keep_default_na=False) if path.exists() else None


def figure(name):
    path = FIGURES / name
    return str(path) if path.exists() else None


def target_tiles():
    tests = read_csv("test_numbers.csv")
    t = dict(zip(tests.metric, tests.value)) if tests is not None else {}
    eff = read_csv("efficiency.csv")
    final = eff[eff.design == "S1_noisedrop_eff (final)"].iloc[0] if eff is not None else None

    def num(key):
        try:
            return float(t[key])
        except (KeyError, ValueError):
            return None

    rows = [  # name, target, value, where, ok
        ("Recall on lies", "≥ 0.90", num("val_recall_on_false"), "val", lambda v: v >= 0.90),
        ("Recall on lies", "≥ 0.90", num("test_recall_on_false"), "shifted test", lambda v: v >= 0.90),
        ("Macro F1", "≥ 0.75", num("test_macro_f1"), "shifted test", lambda v: v >= 0.75),
        ("Parameters", "≤ 25 M", None if final is None else float(final.params_with_encoder) / 1e6, "M, total",
         lambda v: v <= 25),
        ("Latency", "≤ 100 ms", None if final is None else float(final.end_to_end_ms), "ms, CPU",
         lambda v: v <= 100),
        ("ECE", "≤ 0.10", num("ece_val_after"), "val", lambda v: v <= 0.10),
        ("ECE", "≤ 0.10", num("ece_test_after"), "shifted test", lambda v: v <= 0.10),
    ]
    out = []
    for name, target, v, where, ok in rows:
        if v is None:
            continue
        good = ok(v)
        value = f"{v:.1f}" if v >= 10 else (f"{v:.2f}" if v >= 1 else f"{v:.3f}")
        out.append(f"<div class='sl-kpi {'met' if good else 'missed'}'>"
                   f"<div class='sl-kpi-badge'>{'✓ met' if good else '✗ missed'}</div>"
                   f"<div class='sl-kpi-v'>{value}</div><div class='sl-kpi-n'>{name}</div>"
                   f"<div class='sl-kpi-t'>{where} · target {target}</div></div>")
    return "<div class='sl-kpis'>" + "".join(out) + "</div>"


def ablation_frame():
    a = read_csv("ablation_table.csv")
    if a is None:
        return None
    a = a.copy()
    a["f1_mean"] = a.f1_mean.astype(float)
    a["kind"] = np.where(a.config == "S1_noisedrop_eff", "final", "other")
    return a.sort_values("f1_mean", ascending=False)


def efficiency_frame():
    e = read_csv("efficiency.csv")
    if e is None:
        return None
    e = e.copy()
    for c in ["end_to_end_ms", "val_macro_f1", "total_size_mb"]:
        e[c] = e[c].astype(float)
    e["status"] = np.where(e.design.str.contains("final"), "final",
                           np.where(e.dominated_by_end_to_end_ms != "", "dominated", "Pareto front"))
    return e


STRESS = read_csv("stress_tests.csv")
STRESS_METRICS = {"Macro F1": "macro_f1", "Lies passed as true": "lies_passed_as_true",
                  "“Not sure” rate": "not_sure_rate", "Recall on lies": "recall_on_false"}


def stress_plot(metric, split="val"):
    df = STRESS[STRESS.split == split].copy()
    df["test"] = df.perturbation + np.where(df.level.astype(float) > 0, " " + df.level.astype(str), "")
    df["value"] = df[STRESS_METRICS[metric]].astype(float)
    return df[["test", "split", "value"]]


FAILURES = read_csv("failure_cases.csv")


def model_card():
    path = ROOT / "app" / "MODEL_CARD.md"
    return path.read_text() if path.exists() else "Model card not written yet."


# --------------------------------------------------------------------- style ----
THEME = gr.themes.Base(
    font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "monospace"],
).set(
    body_background_fill=CREAM, body_text_color=INK, background_fill_primary=CREAM,
    background_fill_secondary="#EFE5D6", block_background_fill="#FFFBF5", block_border_color="#E2D5C3",
    block_label_background_fill=CREAM, block_label_text_color=WINE, block_title_text_color=WINE,
    border_color_primary="#E2D5C3", input_background_fill="#FFFBF5", input_border_color_focus=WINE,
    button_primary_background_fill=WINE, button_primary_background_fill_hover=INK,
    button_primary_text_color=CREAM, button_secondary_background_fill=INK,
    button_secondary_text_color=CREAM, button_secondary_background_fill_hover=WINE,
    checkbox_background_color_selected=WINE, checkbox_border_color_selected=WINE,
    checkbox_label_background_fill="#FFFBF5", checkbox_label_background_fill_hover="#F3EADD",
    checkbox_label_background_fill_selected=WINE, checkbox_label_text_color=INK,
    checkbox_label_text_color_selected=CREAM, checkbox_label_border_color="#E2D5C3",
    color_accent=WINE, color_accent_soft="#EAD3D3", link_text_color=WINE,
    table_even_background_fill="#FFFBF5", table_odd_background_fill="#F3EADD",
    shadow_drop="none", block_shadow="none", block_radius="4px", button_large_radius="2px",
)

CSS = f"""
.gradio-container {{ max-width: 1180px !important; }}
h1, h2, h3, .sl-n, .sl-kpi-v, .sl-chip, .tab-nav button, button[role=tab] {{
  font-family: 'Oswald', 'Bebas Neue', Impact, sans-serif !important; letter-spacing: .04em; }}
#sl-hero {{ background-color: {WINE}; color: {CREAM}; padding: 26px 30px 18px; border-radius: 4px;
  background-image: radial-gradient(circle at 85% 20%, #7d1a26 0, transparent 45%); }}
#sl-hero h1 {{ color: {CREAM}; font-size: 3.4rem; margin: 0; line-height: 1; text-transform: uppercase; }}
#sl-hero p {{ color: #e9d8d8; margin: 8px 0 0; font-size: 1.05rem; }}
#sl-hero .sl-legend span {{ display:inline-block; margin: 12px 10px 0 0; padding: 3px 10px; font-size: .8rem;
  border: 1px solid {CREAM}; font-family: Oswald, Impact, sans-serif; letter-spacing:.08em; }}
button[role=tab] {{ text-transform: uppercase; font-size: 1.05rem !important; }}
button[role=tab].selected {{ color: {WINE} !important; border-color: {WINE} !important; }}
#sl-check {{ font-family: Oswald, Impact, sans-serif; text-transform: uppercase; letter-spacing:.12em;
  font-size: 1.15rem; }}
.sl-tiles {{ display:grid; grid-template-columns: repeat(4,1fr); gap:8px; }}
.sl-tile {{ padding: 10px 12px; border-radius: 3px; }}
.sl-tile .sl-n {{ font-size: 2.2rem; line-height: 1; }}
.sl-tile .sl-l {{ font-size: .78rem; text-transform: uppercase; letter-spacing: .1em; opacity: .85; }}
.sl-tile.ok, .sl-card.ok .sl-chip {{ background: {INK}; color: {CREAM}; }}
.sl-tile.warn, .sl-card.warn .sl-chip {{ background: {WINE}; color: {CREAM}; }}
.sl-tile.unsure, .sl-card.unsure .sl-chip {{ background: {CREAM}; color: {INK};
  outline: 2px dashed {INK}; outline-offset: -2px; }}
.sl-tile.time {{ background: #EFE5D6; color: {INK}; }}
.sl-card {{ position: relative; background: #FFFBF5; border: 1px solid #E2D5C3; border-left: 6px solid {INK};
  padding: 10px 14px; margin: 8px 0; border-radius: 3px; transition: transform .15s; }}
.sl-card.warn {{ border-left-color: {WINE}; }}
.sl-card.unsure {{ border-left-style: dashed; }}
.sl-card.active {{ box-shadow: 0 0 0 2px {WINE}; transform: translateX(4px); }}
.sl-chip {{ display:inline-block; padding: 2px 10px; font-size: .85rem; border-radius: 2px; }}
.sl-conf {{ position:absolute; right: 14px; top: 10px; font-family: Oswald, Impact, sans-serif;
  font-size: 1.2rem; color: {WINE}; }}
.sl-text {{ margin-top: 6px; font-size: 1.1rem; }}
.sl-idx {{ color: #9b8b78; margin-right: 8px; font-size: .85rem; }}
.sl-text mark {{ background: {WINE}; color: {CREAM}; padding: 0 4px; border-radius: 2px; }}
.sl-unk {{ font-size: .8rem; color: #7a6a58; margin-top: 4px; }}
.sl-empty {{ padding: 30px; text-align:center; color: #9b8b78; border: 1px dashed #cdbca5; }}
.sl-kpis {{ display:grid; grid-template-columns: repeat(auto-fill, minmax(150px,1fr)); gap: 10px; }}
.sl-kpi {{ padding: 14px; border-radius: 3px; position: relative; }}
.sl-kpi.met {{ background: {INK}; color: {CREAM}; }}
.sl-kpi.missed {{ background: {WINE}; color: {CREAM}; }}
.sl-kpi-v {{ font-size: 2.3rem; line-height: 1.1; }}
.sl-kpi-n {{ font-weight: 600; }}
.sl-kpi-t {{ font-size: .75rem; opacity: .75; }}
.sl-kpi-badge {{ display:inline-block; margin-bottom:6px; font-size:.7rem; letter-spacing:.08em;
  border: 1px solid {CREAM}; padding: 1px 6px; text-transform: uppercase; }}
#sl-words label, #sl-sents label {{ border-radius: 2px !important; }}
#sl-hero *, .sl-tile.ok *, .sl-tile.warn *, .sl-kpi *, .sl-card.ok .sl-chip, .sl-card.warn .sl-chip,
.sl-text mark {{ color: {CREAM} !important; }}
.sl-tile.unsure *, .sl-tile.time *, .sl-card.unsure .sl-chip {{ color: {INK} !important; }}
.sl-conf {{ color: {WINE} !important; }}
footer {{ display: none !important; }}
"""
HEAD = ('<link href="https://fonts.googleapis.com/css2?family=Oswald:wght@500;700&display=swap" '
        'rel="stylesheet">')

# -------------------------------------------------------------------- layout ----
with gr.Blocks(title="SecondLook", analytics_enabled=False) as demo:
    gr.HTML("<div id='sl-hero'><h1>SecondLook</h1>"
            "<p>A second look at AI photo descriptions, sentence by sentence.</p>"
            "<div class='sl-legend'><span>✓ READ ALOUD</span><span>! WARN</span><span>? NOT SURE</span></div></div>")
    state = gr.State()

    with gr.Tab("Check"):
        with gr.Row(equal_height=False):
            with gr.Column(scale=5):
                photo = gr.Image(type="pil", label="Photo", sources=["upload", "clipboard"], height=300)
                text = gr.Textbox(label="Description", lines=3, show_label=True,
                                  placeholder="A dog is sitting on a bench. A red bus is parked behind it.")
                button = gr.Button("Check", variant="primary", elem_id="sl-check")
                examples = sorted(p for p in EXAMPLES.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}) \
                    if EXAMPLES.exists() else []
                if examples:
                    gr.Examples([[str(p)] for p in examples], [photo], label="Example photos")
                gr.Examples([["A dog is sitting on a bench. A red bus is parked behind it."],
                             ["A man rides a horse on the beach. A boat is in the water."],
                             ["A cat sleeps on a laptop next to a cup of coffee."]],
                            [text], label="Try a description")
            with gr.Column(scale=6):
                tiles = gr.HTML("<div class='sl-empty'>Results appear here.</div>")
                cards = gr.HTML()
                sent_pick = gr.Radio([], label="Sentence", elem_id="sl-sents")
                word_pick = gr.Radio([], label="Word (suspicion) · click to see where the model looked",
                                     elem_id="sl-words")
                heat = gr.Image(label="Where the model looked", type="pil", height=320, interactive=False)
                with gr.Accordion("Screen-reader summary", open=False):
                    spoken = gr.Textbox(show_label=False, lines=4)
        outs = [state, tiles, cards, sent_pick, word_pick, heat, spoken]
        button.click(run_check, [photo, text], outs)
        text.submit(run_check, [photo, text], outs)
        sent_pick.input(show_sentence, [state, sent_pick], [cards, word_pick, heat])
        word_pick.input(show_word, [state, sent_pick, word_pick], heat)

    with gr.Tab("Results"):
        gr.HTML(target_tiles())
        with gr.Tabs():
            with gr.Tab("Ablations"):
                abl = ablation_frame()
                if abl is not None:
                    gr.BarPlot(abl, x="config", y="f1_mean", color="kind", sort="-y", y_lim=[0.4, 0.9],
                               color_map={"final": WINE, "other": INK}, x_label_angle=-30,
                               tooltip=["config", "f1_mean", "f1_std", "n"], title="Validation macro F1",
                               height=340, show_label=False)
                    with gr.Accordion("Table", open=False):
                        gr.Dataframe(read_csv("ablation_table.csv"), wrap=True)
            with gr.Tab("Efficiency"):
                eff = efficiency_frame()
                if eff is not None:
                    axis = gr.Radio(["Latency (ms)", "Size (MB)"], value="Latency (ms)", show_label=False)
                    cmap = {"final": WINE, "Pareto front": INK, "dominated": "#B8A58C"}

                    def eff_plot(which):
                        col = "end_to_end_ms" if which.startswith("Latency") else "total_size_mb"
                        return gr.ScatterPlot(eff, x=col, y="val_macro_f1", color="status", color_map=cmap,
                                              tooltip=["design", col, "val_macro_f1"], x_title=which,
                                              y_title="val macro F1", height=340, show_label=False)
                    scatter = eff_plot("Latency (ms)")
                    axis.change(eff_plot, axis, scatter)
                    with gr.Accordion("Static Pareto plots and INT8 table", open=False):
                        with gr.Row():
                            gr.Image(figure("pareto_latency.png"), show_label=False)
                            gr.Image(figure("pareto_size.png"), show_label=False)
                        q = read_csv("quantization.csv")
                        if q is not None:
                            gr.Dataframe(q, wrap=True)
            with gr.Tab("Robustness"):
                if STRESS is not None:
                    with gr.Row():
                        metric = gr.Radio(list(STRESS_METRICS), value="Macro F1", show_label=False, scale=3)
                        split = gr.Radio(["val", "test"], value="val", show_label=False, scale=1)
                    stress = gr.BarPlot(stress_plot("Macro F1"), x="test", y="value", color="split",
                                        color_map={"val": INK, "test": WINE}, x_label_angle=-35, sort=None,
                                        tooltip=["test", "value"], height=360, show_label=False)
                    metric.change(stress_plot, [metric, split], stress)
                    split.change(stress_plot, [metric, split], stress)
                    with gr.Accordion("Shortcut checks and full table", open=False):
                        sc = read_csv("shortcut_checks.csv")
                        if sc is not None:
                            gr.Dataframe(sc, wrap=True)
                        gr.Dataframe(STRESS, wrap=True)
            with gr.Tab("Calibration"):
                with gr.Row():
                    gr.Image(figure("reliability.png"), show_label=False)
                    tests = read_csv("test_numbers.csv")
                    if tests is not None:
                        gr.Dataframe(tests, wrap=True, max_height=420)
            with gr.Tab("Failures"):
                if FAILURES is not None:
                    case = gr.Radio(list(FAILURES.case), value=FAILURES.case.iloc[0], label="Case")
                    fail_img = gr.Image(figure(f"failure_{FAILURES.case.iloc[0]}.png"), show_label=False)
                    case.change(lambda c: figure(f"failure_{c}.png"), case, fail_img)
            with gr.Tab("M-HalDetect"):
                mhal = read_csv("mhal_test.csv")
                if mhal is None:
                    gr.HTML("<div class='sl-empty'>Not run yet.</div>")
                else:
                    gr.Dataframe(mhal, wrap=True)

    with gr.Tab("Model card"):
        gr.Markdown(model_card())


if __name__ == "__main__":
    demo.launch(theme=THEME, css=CSS, head=HEAD)
