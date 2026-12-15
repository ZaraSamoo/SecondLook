"""SecondLook dashboard: live demo, results, model card.

    python app/app.py            # then open the printed local URL

Needs app/assets/{checkpoint.pt, vocab.json, final_model.json} (tools/export_demo_assets.py) and results/.
Optional: put a few .jpg/.png photos in app/examples/ to get clickable example photos.
Tabs Your turn / Live / Lab need tools/export_demo_data.py (results/demo_preds_*.csv, app/game/).
"""
import html
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app"))

import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from PIL import Image, ImageDraw, ImageFilter, ImageFont  # noqa: E402

from src.explain import model_view  # noqa: E402
from src.infer import SecondLook  # noqa: E402

RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
EXAMPLES = ROOT / "app" / "examples"

from charts import (CSS as CHART_CSS, before_after, card, failure_cards, hbars, kpi, lines, model_card_html,  # noqa: E402
                    reliability, scatter, vbars)
from extras import (CSS as EXTRA_CSS, GREY, ICE, LIME_DARK, LINE, MIST, NAVY, SOFT, TOUR_JS, WHITE, YELLOW,  # noqa: E402
                    PREDS, build_game, build_lab, build_live, build_tour)
ICON = {"read aloud": "✓", "warn": "!", "not sure": "?"}
HEAT = LinearSegmentedColormap.from_list("secondlook", [NAVY, SOFT, "#9CC23A", YELLOW])

checker = SecondLook(ROOT / "app" / "assets")
checker.check(Image.new("RGB", (224, 224)), "a warm up sentence.")  # first call is slow; do it at start-up


# ------------------------------------------------------------------ demo tab ----
def heat_overlay(image, grid, top=3):
    """Spotlight on the 224x224 crop the model saw: one square per cell of its 7x7 grid.

    Bright cells got more of this word's attention; the `top` cells are boxed and numbered with their share.
    """
    view = model_view(image.convert("RGB")).resize((448, 448), Image.BICUBIC)
    g = np.asarray(grid, float)
    share = g / (g.sum() + 1e-8)
    norm = (g - g.min()) / (g.max() - g.min() + 1e-8)
    light = 0.42 + 0.58 * norm ** 1.3                                   # dim the cells it ignored
    mask = Image.fromarray((light * 255).astype(np.uint8)).resize((448, 448), Image.NEAREST)
    mask = mask.filter(ImageFilter.GaussianBlur(6))                     # soft cell edges
    dark = Image.new("RGB", view.size, NAVY)
    out = Image.composite(view, dark, mask)
    cell = 448 / 7
    lines = Image.new("RGBA", out.size, (0, 0, 0, 0))
    grid_draw = ImageDraw.Draw(lines)
    for k in range(1, 7):                                               # faint grid: what the model sees
        grid_draw.line([(k * cell, 0), (k * cell, 448)], fill=(255, 255, 255, 45), width=1)
        grid_draw.line([(0, k * cell), (448, k * cell)], fill=(255, 255, 255, 45), width=1)
    out = Image.alpha_composite(out.convert("RGBA"), lines).convert("RGB")
    draw = ImageDraw.Draw(out)
    font = ImageFont.load_default(size=15) if hasattr(ImageFont, "load_default") else None
    for rank, idx in enumerate(np.argsort(share.ravel())[::-1][:top], 1):
        r, c = divmod(int(idx), 7)
        box = [c * cell + 2, r * cell + 2, (c + 1) * cell - 2, (r + 1) * cell - 2]
        draw.rectangle(box, outline=YELLOW, width=4 if rank == 1 else 2)
        label = f"{rank} · {100 * share.ravel()[idx]:.0f}%"
        draw.rectangle([box[0], box[1], box[0] + 64, box[1] + 20], fill=YELLOW)
        draw.text((box[0] + 4, box[1] + 2), label, fill=NAVY, font=font)
    return out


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


TESTS = read_csv("test_numbers.csv")
TN = dict(zip(TESTS.metric, TESTS.value)) if TESTS is not None else {}


def tnum(key):
    try:
        return float(TN[key])
    except (KeyError, ValueError):
        return None


def target_tiles():
    eff = read_csv("efficiency.csv")
    final = eff[eff.design == "S1_noisedrop_eff (final)"].iloc[0] if eff is not None else None
    rows = [  # name, where, value, target text, ok, bar fill (0..1), target marker (0..1)
        ("Recall on lies", "validation", tnum("val_recall_on_false"), "≥ 0.90", lambda v: v >= 0.90, lambda v: v, 0.90),
        ("Recall on lies", "shifted test", tnum("test_recall_on_false"), "≥ 0.90", lambda v: v >= 0.90, lambda v: v, 0.90),
        ("Macro F1", "shifted test", tnum("test_macro_f1"), "≥ 0.75", lambda v: v >= 0.75, lambda v: v, 0.75),
        ("Parameters (M)", "incl. frozen encoder", None if final is None else float(final.params_with_encoder) / 1e6,
         "≤ 25", lambda v: v <= 25, lambda v: v / 25, None),
        ("Latency (ms)", "CPU, 1 thread", None if final is None else float(final.end_to_end_ms), "≤ 100",
         lambda v: v <= 100, lambda v: v / 100, None),
        ("ECE", "validation", tnum("ece_val_after"), "≤ 0.10", lambda v: v <= 0.10, lambda v: v / 0.4, 0.25),
        ("ECE", "shifted test", tnum("ece_test_after"), "≤ 0.10", lambda v: v <= 0.10, lambda v: v / 0.4, 0.25),
    ]
    out = []
    for i, (name, where, v, target, ok, fill, mark) in enumerate(rows):
        if v is None:
            continue
        good = ok(v)
        value = f"{v:.1f}" if v >= 10 else (f"{v:.2f}" if v >= 1 else f"{v:.3f}")
        out.append(kpi(value, name, f"{'✓ met' if good else '✗ missed'} · {where} · target {target}",
                       "navy" if good else "lime", fill(v), mark, i * 80))
    why = ("<details class='why'><summary>Why are three targets missed?</summary><p>All three are on the "
           "<b>shifted</b> test set. Its planted words differ from training (distance 0.443 vs 0.084), and the model "
           "partly learned which words are usually planted. The model is frozen and the test set may only be used "
           "once, so these numbers are reported as they are and explained in the report. On validation the same "
           "model meets the recall and ECE targets.</p></details>")
    return "<div class='kp-grid'>" + "".join(out) + "</div>" + why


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


FAILURES = read_csv("failure_cases.csv")


def read_json(name):
    import json
    return json.load(open(RESULTS / name))


INFO_T = float(read_json("FINAL_MODEL.json")["temperature"])


def stress_chart(metric):
    col = STRESS_METRICS[metric]
    names = {"none": "no change", "blank": "blank photo", "swap": "wrong photo", "cover": "covered",
             "truncate": "cut short", "typos_any": "typos (any word)", "typos_other": "typos (not the lie)"}
    val, test = STRESS[STRESS.split == "val"], STRESS[STRESS.split == "test"]
    keys = list(dict.fromkeys(zip(val.perturbation, val.level.astype(float))))
    cats = [names.get(p, p) + (f" {lv:g}" if p not in ("none", "blank", "swap") else "") for p, lv in keys]

    def get(frame, k):
        m = frame[(frame.perturbation == k[0]) & (frame.level.astype(float) == k[1])]
        return float(m[col].iloc[0]) if len(m) else None
    series = {"validation": [get(val, k) for k in keys], "shifted test": [get(test, k) for k in keys]}
    hi = max(v for vs in series.values() for v in vs if v is not None)
    hi = 1.0 if hi > 0.5 else 0.5
    better = "lower is better" if col in ("lies_passed_as_true",) else ("" if col == "not_sure_rate" else "higher is better")
    return card(vbars(cats, series, {"validation": NAVY, "shifted test": LIME_DARK}, hi=hi),
                f"{metric}{' · ' + better if better else ''}", "Hover a bar for its exact value.")


def calibration_cards():
    t = tnum
    cards_ = [before_after(t("ece_val_before"), t("ece_val_after"), "ECE · validation", 0.10, 0),
              before_after(t("ece_test_before"), t("ece_test_after"), "ECE · shifted test", 0.10, 100),
              kpi(f"{INFO_T:.2f}", "Temperature", "fitted on validation; divides the logit", "navy", delay=200),
              kpi(f"{t('nll_test_before'):.2f} → {t('nll_test_after'):.2f}", "NLL · shifted test",
                  "lower is better", "lime", delay=300)]
    return "<div class='kp-grid'>" + "".join(cards_) + "</div>"


def zone_light():
    info = read_json("FINAL_MODEL.json")
    a, b = 100 * info["t_pass"], 100 * info["t_flag"]
    return (f"<div class='zl'><div class='ok' style='width:{a}%'>READ</div><div class='ns' style='width:{b - a}%'>"
            f"NOT SURE</div><div class='warn' style='width:{100 - b}%'>WARN</div></div>"
            f"<div class='zl-marks'><span style='left:{a}%'>{a / 100:.2f}</span><span style='left:{b}%'>"
            f"{b / 100:.2f}</span></div><div class='zl-axis'><span>p(false) = 0</span><span>1</span></div>"
            "<ul class='zl-list'><li><b>Read aloud</b> if p(false) ≤ " + f"{a / 100:.2f}" + "</li>"
            "<li><b>Warn</b> if p(false) ≥ " + f"{b / 100:.2f}" + " (keeps ≥ 90% of lies flagged on validation)</li>"
            "<li><b>Not sure</b> in between: ask a person.</li></ul>")


def card_badges():
    eff = read_csv("efficiency.csv")
    final = eff[eff.design == "S1_noisedrop_eff (final)"].iloc[0] if eff is not None else None
    b = [(f"{tnum('val_macro_f1'):.3f}", "val F1", "lime"), (f"{tnum('test_macro_f1'):.3f}", "shifted-test F1", ""),
         (f"{tnum('ece_val_after'):.3f}", "val ECE", "")]
    if final is not None:
        b += [(f"{float(final.params_with_encoder) / 1e6:.2f} M", "parameters", ""),
              (f"{float(final.end_to_end_ms):.0f} ms", "CPU latency", "")]
    return b + [("3", "answers", "lime"), ("FOIL-COCO", "data", "")]


def model_card():
    path = ROOT / "app" / "MODEL_CARD.md"
    return path.read_text() if path.exists() else "Model card not written yet."


# --------------------------------------------------------------------- style ----
THEME = gr.themes.Base(
    font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "monospace"],
).set(
    body_background_fill=GREY, body_text_color=NAVY, background_fill_primary=ICE,
    background_fill_secondary=MIST, block_background_fill=WHITE, block_border_color=LINE,
    block_label_background_fill=ICE, block_label_text_color=NAVY, block_title_text_color=NAVY,
    border_color_primary=LINE, input_background_fill=WHITE, input_border_color_focus=NAVY,
    button_primary_background_fill=YELLOW, button_primary_background_fill_hover=NAVY,
    button_primary_text_color=NAVY, button_primary_text_color_hover=YELLOW,
    button_secondary_background_fill=NAVY, button_secondary_text_color=ICE,
    button_secondary_background_fill_hover=SOFT,
    checkbox_background_color_selected=YELLOW, checkbox_border_color_selected=YELLOW,
    checkbox_label_background_fill=WHITE, checkbox_label_background_fill_hover=MIST,
    checkbox_label_background_fill_selected=NAVY, checkbox_label_text_color=NAVY,
    checkbox_label_text_color_selected=ICE, checkbox_label_border_color=LINE,
    color_accent=NAVY, color_accent_soft=MIST, link_text_color=NAVY,
    table_even_background_fill=WHITE, table_odd_background_fill=ICE,
    shadow_drop="none", block_shadow="none", block_radius="6px", button_large_radius="6px",
)

CSS = f"""
.gradio-container {{ max-width: 1180px !important; margin: 0 auto !important; overflow: visible !important; }}
h1, h2, h3, .sl-n, .sl-kpi-v, .sl-chip, button[role=tab] {{
  font-family: 'Oswald', 'Bebas Neue', Impact, sans-serif !important; letter-spacing: .04em; }}
html, body {{ overflow-x: hidden; }}
#sl-hero {{ background-color: {NAVY}; border-radius: 0; box-sizing: border-box;
  width: 100vw; margin-left: calc(50% - 50vw); margin-top: -16px;
  padding: 26px max(30px, calc(50vw - 560px)) 18px;
  background-image: radial-gradient(circle at 90% 10%, {SOFT} 0, transparent 50%); }}
.block:has(> #sl-hero), .html-container:has(#sl-hero), div:has(> #sl-hero) {{ overflow: visible !important; padding: 0 !important; }}
#sl-hero h1 {{ font-size: 3.4rem; margin: 0; line-height: 1; text-transform: uppercase; }}
#sl-hero p {{ margin: 8px 0 0; font-size: 1.05rem; opacity: .85; }}
#sl-hero .sl-legend span {{ display:inline-block; margin: 12px 10px 0 0; padding: 3px 10px; font-size: .8rem;
  border: 1px solid {YELLOW}; border-radius: 4px; font-family: Oswald, Impact, sans-serif; letter-spacing:.08em; }}
button[role=tab] {{ text-transform: uppercase; font-size: 1.05rem !important; }}
button[role=tab] {{ color: {WHITE} !important; }}
button[role=tab].selected {{ color: {YELLOW} !important; border-color: {YELLOW} !important;
  border-bottom-width: 3px !important; }}
#sl-check {{ font-family: Oswald, Impact, sans-serif; text-transform: uppercase; letter-spacing:.12em;
  font-size: 1.15rem; }}
.sl-tiles {{ display:grid; grid-template-columns: repeat(4,1fr); gap:8px; }}
.sl-tile {{ padding: 10px 12px; border-radius: 6px; }}
.sl-tile .sl-n {{ font-size: 2.2rem; line-height: 1; }}
.sl-tile .sl-l {{ font-size: .78rem; text-transform: uppercase; letter-spacing: .1em; opacity: .85; }}
.sl-tile.ok, .sl-card.ok .sl-chip {{ background: {NAVY}; }}
.sl-tile.warn, .sl-card.warn .sl-chip {{ background: {YELLOW}; }}
.sl-tile.unsure, .sl-card.unsure .sl-chip {{ background: {WHITE}; outline: 2px dashed {NAVY}; outline-offset: -2px; }}
.sl-tile.time {{ background: {MIST}; }}
.sl-card {{ position: relative; background: {WHITE}; border: 1px solid {LINE}; border-left: 6px solid {NAVY};
  padding: 10px 14px; margin: 8px 0; border-radius: 6px; transition: transform .15s; }}
.sl-card.warn {{ border-left-color: {YELLOW}; background: #F8FFD9; }}
.sl-card.unsure {{ border-left-style: dashed; }}
.sl-card.active {{ box-shadow: 0 0 0 2px {NAVY}; transform: translateX(4px); }}
.sl-chip {{ display:inline-block; padding: 2px 10px; font-size: .85rem; border-radius: 4px; }}
.sl-conf {{ position:absolute; right: 14px; top: 10px; font-family: Oswald, Impact, sans-serif; font-size: 1.2rem; }}
.sl-text {{ margin-top: 6px; font-size: 1.1rem; }}
.sl-idx {{ margin-right: 8px; font-size: .85rem; opacity: .5; }}
.sl-text mark {{ background: {YELLOW}; padding: 0 4px; border-radius: 3px; box-shadow: inset 0 -2px 0 {NAVY}; }}
.sl-unk {{ font-size: .8rem; opacity: .7; margin-top: 4px; }}
.sl-empty {{ padding: 30px; text-align:center; opacity: .6; border: 1px dashed {SOFT}; border-radius: 6px; }}
.sl-kpis {{ display:grid; grid-template-columns: repeat(auto-fill, minmax(150px,1fr)); gap: 10px; }}
.sl-kpi {{ padding: 14px; border-radius: 6px; }}
.sl-kpi.met {{ background: {NAVY}; }}
.sl-kpi.missed {{ background: {YELLOW}; }}
.sl-kpi-v {{ font-size: 2.3rem; line-height: 1.1; }}
.sl-kpi-n {{ font-weight: 600; }}
.sl-kpi-t {{ font-size: .75rem; opacity: .75; }}
.sl-kpi-badge {{ display:inline-block; margin-bottom:6px; font-size:.7rem; letter-spacing:.08em;
  border: 1px solid currentColor; border-radius: 4px; padding: 1px 6px; text-transform: uppercase; }}
#sl-words label, #sl-sents label {{ border-radius: 6px !important; }}
/* text colours last so Gradio's defaults cannot win */
#sl-hero *, .sl-tile.ok *, .sl-kpi.met *, .sl-card.ok .sl-chip {{ color: {ICE} !important; }}
#sl-hero h1 {{ color: {YELLOW} !important; }}
.sl-tile.warn *, .sl-tile.unsure *, .sl-tile.time *, .sl-kpi.missed *, .sl-card.warn .sl-chip,
.sl-card.unsure .sl-chip, .sl-text mark, .sl-conf {{ color: {NAVY} !important; }}
button.gallery-item {{ background: {WHITE} !important; border-color: {LINE} !important; }}
button.gallery-item, button.gallery-item * {{ color: {NAVY} !important; }}
.heat-note {{ background: {WHITE}; border-radius: 8px; padding: 10px 14px; font-size: .88rem; color: {NAVY}; }}
.heat-note * {{ color: {NAVY} !important; }}
details.why {{ background: {WHITE}; border-radius: 10px; padding: 10px 16px; margin-top: 10px; color: {NAVY}; }}
details.why * {{ color: {NAVY} !important; }}
details.why summary {{ cursor: pointer; font-weight: 600; }}
.zl-list {{ color: {NAVY}; margin-top: 12px; padding-left: 18px; }} .zl-list * {{ color: {NAVY} !important; }}
button.gallery-item:hover {{ background: {YELLOW} !important; }}
footer {{ display: none !important; }}
.sl-sub {{ margin: 22px 0 8px !important; color: {NAVY} !important; }}
.kp-grid + .ch-card, .ch-card + .kp-grid {{ margin-top: 12px; }}
""" + EXTRA_CSS + CHART_CSS
HEAD = ('<link href="https://fonts.googleapis.com/css2?family=Oswald:wght@500;700&display=swap" '
        'rel="stylesheet">')


# ------------------------------------------------- coverage and word analyses ----
RC = read_csv("risk_coverage.csv")
RC_POINTS = read_csv("risk_coverage_points.csv")
WORDS = read_csv("word_catch.csv")
WORD_GROUPS = read_csv("word_catch_groups.csv")
MULTI = read_csv("multi_error.csv")


def coverage_html():
    """Risk-coverage curves for val and shifted test, plus the app's own operating point."""
    names = {"val": ("Validation", NAVY), "test": ("Shifted test", LIME_DARK)}
    series, points, tiles = [], [], []
    for split, (name, color) in names.items():
        r = RC[RC.split == split]
        series.append((name, r.coverage, r.accuracy, color))
        pt = RC_POINTS[RC_POINTS.split == split].iloc[0]
        points.append((name, pt.app_coverage, pt.app_accuracy, color, f"{pt.app_accuracy:.0%} right"))
        tone = "navy" if split == "val" else "lime"
        top10 = r[r.coverage <= 0.1001].accuracy.iloc[-1]
        tiles.append(kpi(f"{top10:.0%}", f"{name}: surest 10%", "accuracy if it answered only these",
                         tone=tone, frac=top10, delay=len(tiles) * 120))
        tiles.append(kpi(f"{pt.app_coverage:.0%}", f"{name}: answered", 'the rest get "not sure"',
                         tone=tone, frac=pt.app_coverage, delay=len(tiles) * 120))
    lo = float(min(RC.accuracy.min(), RC_POINTS.app_accuracy.min()))
    chart = lines(series, points, "coverage (share of sentences the model answers)", "accuracy on answered",
                  y0=max(0.0, round(lo - 0.05, 1)), y1=1.0)
    return (f"<div class='kp-grid'>{''.join(tiles)}</div>"
            + card(chart, "Answer less, be right more often?",
                   "Sentences sorted from most to least confident; left = only the surest answers. "
                   'On validation the curve stays high, so "not sure" removes mistakes. On the shifted test '
                   "even the surest 10% are often wrong: the model is confidently wrong on unfamiliar lies."))


def words_html():
    """Which planted words get caught, grouped by how often they were planted in the training pool."""
    rows = [(f"planted {r.times_planted} ({r.test_lies} lies)", r.warned) for r in WORD_GROUPS.itertuples()]
    ranked = WORDS[WORDS.n_test >= 20].sort_values("warned", ascending=False)
    top = [(f"{r.wrong_word} ({r.n_test})", r.warned) for r in ranked.head(6).itertuples()]
    low = [(f"{r.wrong_word} ({r.n_test})", r.warned) for r in ranked.tail(6).iloc[::-1].itertuples()]
    return (card(hbars(rows, digits=2, highlight=[rows[-1][0]]), "Lies caught on the shifted test",
                 "Grouped by how often the wrong word was planted in the training pool (counted on validation). "
                 "Words the model rarely saw as lies are rarely caught: it learned which words are often fake.")
            + "<div class='kp-grid'>"
            + card(hbars(top, digits=2), "Caught most", "share of lies warned (test lies with this word)")
            + card(hbars(low, digits=2), "Caught least", "share of lies warned (test lies with this word)")
            + "</div>")


def multi_html():
    """Two-wrong-words check on the game photos."""
    rows = [(kind, float((MULTI[MULTI.kind == kind].answer == "warn").mean()))
            for kind in ["true", "first wrong", "second wrong", "both wrong"]]
    both = MULTI[MULTI.kind == "both wrong"]
    warned, two = int((both.answer == "warn").sum()), int((both.n_wrong_flagged == 2).sum())
    tiles = (kpi(f"{warned}/{len(both)}", "two wrong words: warned", "the user is still warned",
                 tone="navy", frac=warned / len(both))
             + kpi(f"{two}/{len(both)}", "both words highlighted", "usually only one is",
                   tone="lime", frac=two / len(both), delay=120))
    return (f"<div class='kp-grid'>{tiles}</div>"
            + card(hbars(rows, digits=2), "Share of sentences warned",
                   "5 game photos (validation), 4 versions of one sentence each. FOIL-COCO always plants one "
                   "wrong word, so two is outside training. A small sanity check, not a benchmark."))


# -------------------------------------------------------------------- layout ----
with gr.Blocks(title="SecondLook", analytics_enabled=False) as demo:
    gr.HTML("<div id='sl-hero'><h1>SecondLook</h1>"
            "<p>A second look at AI photo descriptions, sentence by sentence.</p>"
            "<div class='sl-legend'><span>✓ READ ALOUD</span><span>! WARN</span><span>? NOT SURE</span></div></div>")
    state = gr.State()

    with gr.Tab("Tour"):
        build_tour()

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
                gr.HTML("<div class='heat-note'><b>The model sees the photo as a 7×7 grid.</b> Bright squares got most of "
                        "its attention for the chosen word; the numbered boxes are its top 3 and their share (an even "
                        "spread would be 2% each). Attention is a hint, not an object detector: it is often near the "
                        "object, but spread out, and for a planted lie there is nothing to find. "
                        "SecondLook names the suspicious word; it does not say what the object really is.</div>")
                with gr.Accordion("Screen-reader summary", open=False):
                    spoken = gr.Textbox(show_label=False, lines=4)
        outs = [state, tiles, cards, sent_pick, word_pick, heat, spoken]
        button.click(run_check, [photo, text], outs)
        text.submit(run_check, [photo, text], outs)
        sent_pick.input(show_sentence, [state, sent_pick], [cards, word_pick, heat])
        word_pick.input(show_word, [state, sent_pick, word_pick], heat)

    with gr.Tab("Your turn"):
        build_game(checker, heat_overlay)

    with gr.Tab("Live"):
        build_live()

    with gr.Tab("Lab"):
        build_lab()

    with gr.Tab("Results"):
        gr.HTML(target_tiles())
        with gr.Tabs():
            with gr.Tab("Ablations"):
                abl = ablation_frame()
                if abl is not None:
                    names = {"S1_noisedrop_eff": "S1 + noise + dropout ★ final"}
                    rows = [(names.get(r.config, r.config), r.f1_mean) for r in abl.itertuples()]
                    err = {names.get(r.config, r.config): float(r.f1_std) for r in abl.itertuples()
                           if str(r.f1_std) not in ("", "nan")}
                    gr.HTML(card(hbars(rows, lo=0.4, hi=0.9, highlight=(names["S1_noisedrop_eff"],), err=err),
                                 "Validation macro F1", "Mean ± std over 3 seeds where run (n in the table). "
                                 "Axis starts at 0.4."))
                    with gr.Accordion("Table", open=False):
                        gr.Dataframe(read_csv("ablation_table.csv"), wrap=True)
            with gr.Tab("Efficiency"):
                eff = efficiency_frame()
                if eff is not None:
                    axis = gr.Radio(["Latency (ms)", "Latency, zoomed", "Size (MB)"], value="Latency (ms)",
                                    show_label=False)

                    def eff_plot(which):
                        col = "end_to_end_ms" if which.startswith("Latency") else "total_size_mb"
                        zoom = which == "Latency, zoomed"
                        which = "Latency (ms)" if zoom else which
                        dom = "dominated_by_end_to_end_ms" if col == "end_to_end_ms" else "dominated_by_total_size_mb"
                        pts = [{"x": float(r[col]), "y": float(r.val_macro_f1),
                                "label": r.design.replace("S1_noisedrop_eff", "final").replace(" (final)", " ★")
                                .replace("_eff", ""),
                                "kind": "final" if "final" in r.design else ("dominated" if r[dom] else "front")}
                               for _, r in eff.iterrows() if not zoom or float(r[col]) > 40]
                        return card(scatter(pts, which + " · lower is better", "validation macro F1 · higher is better"),
                                    f"Accuracy against {which.split(' (')[0].lower()}",
                                    "Hover a point for its numbers. Latency = photo encoder + model, CPU, 1 thread.")
                    scatter_html = gr.HTML(eff_plot("Latency (ms)"))
                    axis.change(eff_plot, axis, scatter_html)
                    q = read_csv("quantization.csv")
                    if q is not None:
                        q = q.set_index("model")
                        f32, i8 = q.loc["final FP32"], q.loc["final INT8 dynamic"]
                        gr.HTML("<div class='kp-grid' style='margin-top:12px'>"
                                + kpi(f"{f32.size_mb:.2f} → {i8.size_mb:.2f} MB", "INT8: size", "smaller", "lime", 0) +
                                kpi(f"{f32.head_ms:.1f} → {i8.head_ms:.1f} ms", "INT8: model time", "slower on this CPU",
                                    "navy", delay=80) +
                                kpi(f"{float(f32.val_macro_f1):.3f} → {float(i8.val_macro_f1):.3f}", "INT8: val F1",
                                    "almost unchanged", "white", delay=160) + "</div>")
                    with gr.Accordion("Static Pareto plots and tables", open=False):
                        with gr.Row():
                            gr.Image(figure("pareto_latency.png"), show_label=False)
                            gr.Image(figure("pareto_size.png"), show_label=False)
                        gr.Dataframe(read_csv("quantization.csv"), wrap=True)
            with gr.Tab("Robustness"):
                if STRESS is not None:
                    metric = gr.Radio(list(STRESS_METRICS), value="Macro F1", show_label=False)
                    stress_html = gr.HTML(stress_chart("Macro F1"))
                    metric.change(stress_chart, metric, stress_html)
                    with gr.Accordion("Shortcut checks and full table", open=False):
                        sc = read_csv("shortcut_checks.csv")
                        if sc is not None:
                            gr.Dataframe(sc, wrap=True)
                        gr.Dataframe(STRESS, wrap=True)
            with gr.Tab("Calibration"):
                gr.HTML(calibration_cards())
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5):
                        test_preds = PREDS.get("test")
                        if test_preds is not None:
                            gr.HTML(card(reliability(test_preds.p, test_preds.label, INFO_T),
                                         "Reliability · shifted test", "Closer to the dashed line = more honest."))
                        else:
                            gr.Image(figure("reliability.png"), show_label=False)
                    with gr.Column(scale=5):
                        gr.HTML(card(zone_light(), "Three answers from one number",
                                     "Thresholds fitted on validation only, then frozen."))
                with gr.Accordion("All numbers", open=False):
                    if TESTS is not None:
                        gr.Dataframe(TESTS, wrap=True)
            with gr.Tab("Coverage"):
                if RC is not None and RC_POINTS is not None:
                    gr.HTML(coverage_html())
            with gr.Tab("Words"):
                if WORDS is not None and WORD_GROUPS is not None:
                    gr.HTML(words_html())
                if MULTI is not None:
                    gr.HTML("<h3 class='sl-sub'>Two wrong words in one sentence</h3>" + multi_html())
                    with gr.Accordion("All 20 sentences", open=False):
                        gr.Dataframe(MULTI[["photo", "kind", "sentence", "answer", "p_false", "wrong_words",
                                            "wrong_scores", "flagged"]], wrap=True)
            with gr.Tab("Failures"):
                if FAILURES is not None:
                    gr.HTML("<div class='fc-intro'>Six mistakes, picked by fixed rules, one per root cause. "
                            "The brief asks for at least five, each with a cause and a fix. "
                            "Highlighted word = the word the model flagged. Open a card for the cause and fix.</div>" + failure_cards(FAILURES, FIGURES))
            mhal = read_csv("mhal_test.csv")  # tab appears only once M-HalDetect results exist
            if mhal is not None:
                with gr.Tab("M-HalDetect"):
                    gr.Dataframe(mhal, wrap=True)

    with gr.Tab("Model card"):
        gr.HTML(model_card_html(model_card(), card_badges()))


if __name__ == "__main__":
    demo.launch(theme=THEME, css=CSS, head=HEAD, js=TOUR_JS)
