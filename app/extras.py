"""Interactive tabs of the SecondLook dashboard: Tour, Your turn, Live and Lab.

Data: results/*.csv (always in the repo) and, from tools/export_demo_data.py,
results/demo_preds_{val,test}.csv and app/game/. Tabs that need missing files say so.
Nothing here trains or tunes: thresholds in the Lab are for exploring only; the model's
own thresholds were fixed on validation (results/FINAL_MODEL.json).
"""
import base64
import html
import io
import json
import os
import time
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DEMO = Path(os.environ.get("SECONDLOOK_DEMO_DIR", ROOT))       # where demo_preds / game live (tests override)
RESULTS = ROOT / "results"

YELLOW, NAVY, ICE = "#E6FF28", "#104A55", "#F6F7F2"   # lime (accent / warn), dark teal (main), off-white
WHITE, MIST, LINE, SOFT = "#FFFFFF", "#E8EBE3", "#D5D9CF", "#2F6B76"
GREY, LIME_DARK = "#8E8D92", "#9CC200"                # LIME_DARK: lime that still shows on white

INFO = json.load(open(RESULTS / "FINAL_MODEL.json"))
T_PASS, T_FLAG = float(INFO["t_pass"]), float(INFO["t_flag"])


def _csv(path):
    return pd.read_csv(path, keep_default_na=False) if Path(path).exists() else None


def _num(frame, key_col, key, col):
    try:
        return float(frame.loc[frame[key_col] == key, col].iloc[0])
    except Exception:  # noqa: BLE001 - a missing number just hides that bar
        return None


def _thumb(path, size=520):
    if not Path(path).exists():
        return ""
    im = Image.open(path).convert("RGB")
    im.thumbnail((size, size))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def chip(answer):
    cls = {"read aloud": "ok", "warn": "warn", "not sure": "unsure"}[answer]
    icon = {"read aloud": "✓", "warn": "!", "not sure": "?"}[answer]
    return f"<span class='sl-card {cls}' style='all:unset'><span class='sl-chip'>{icon} {answer.upper()}</span></span>"


def answer_of(p, t_pass=T_PASS, t_flag=T_FLAG):
    return np.where(p >= t_flag, "warn", np.where(p <= t_pass, "read aloud", "not sure"))


# ======================================================================= TOUR ====
TN = dict(zip(*_csv(RESULTS / "test_numbers.csv")[["metric", "value"]].T.values)) \
    if (RESULTS / "test_numbers.csv").exists() else {}
ABL = _csv(RESULTS / "ablation_table.csv")
SHORT = _csv(RESULTS / "shortcut_checks.csv")
EFF = _csv(RESULTS / "efficiency.csv")
QUANT = _csv(RESULTS / "quantization.csv")


def tn(key, default=float("nan")):
    try:
        return float(TN[key])
    except (KeyError, ValueError):
        return default


def bars(rows, lo=0.0, hi=1.0, highlight=(), fmt="{:.3f}"):
    """rows: (label, value). Animated horizontal bars; labels in `highlight` are lime."""
    out = []
    for label, v in rows:
        if v is None:
            continue
        w = 100 * (v - lo) / (hi - lo)
        cls = " hi" if label in highlight else ""
        out.append(f"<div class='tb-row{cls}'><div class='tb-lab'>{html.escape(label)}</div>"
                   f"<div class='tb-track'><div class='tb-bar' style='width:{max(w, 1):.1f}%'></div></div>"
                   f"<div class='tb-val'>{fmt.format(v)}</div></div>")
    return "<div class='tb-bars'>" + "".join(out) + "</div>"


def boxes(items, shown):
    """Pipeline diagram: items appear one by one."""
    return "<div class='tb-flow'>" + "".join(
        f"<div class='tb-box{' on' if i < shown else ''}{' ' + kind if kind else ''}'>{t}</div>"
        for i, (t, kind) in enumerate(items)) + "</div>"


def big(value, label, cls=""):
    return f"<div class='tb-big {cls}'><div class='tb-big-v'>{value}</div><div class='tb-big-l'>{label}</div></div>"


def zone_bar(t_pass, t_flag, show_lines=True):
    a, b = 100 * t_pass, 100 * t_flag
    lines = (f"<div class='tz-mark' style='left:{a}%'>{t_pass:.2f}</div>"
             f"<div class='tz-mark' style='left:{b}%'>{t_flag:.2f}</div>") if show_lines else ""
    return (f"<div class='tz'><div class='tz-ok' style='width:{a}%'>READ ALOUD</div>"
            f"<div class='tz-ns' style='width:{b - a}%'>NOT SURE</div>"
            f"<div class='tz-warn' style='width:{100 - b}%'>WARN</div>{lines}</div>"
            "<div class='tz-axis'><span>p(false) = 0</span><span>1</span></div>")


FAIL_A = _thumb(RESULTS / "figures" / "failure_A.png", 900)


def _abl(cfg):
    return _num(ABL, "config", cfg, "f1_mean") if ABL is not None else None


def _short(run, col):
    return _num(SHORT, "run", run, col) if SHORT is not None else None


def _eff(design, col):
    return _num(EFF, "design", design, col) if EFF is not None else None


def visual_problem(step):
    words = "a dog is sleeping on the <w>couch</w> next to a cat".split()
    text = " ".join(f"<mark>{w[3:-4]}</mark>" if w.startswith("<w>") and step >= 1 else
                    (w[3:-4] if w.startswith("<w>") else w) for w in words)
    verdict = chip("warn") if step >= 2 else "<span class='tb-dim'>…</span>"
    return (f"<div class='tb-phone'><div class='tb-phone-top'>🔊 AI description</div>"
            f"<div class='tb-say'>“{text}”</div><div class='tb-verdict'>{verdict}</div></div>")


def visual_data(step):
    pair = ("<div class='tb-pair'><div class='tb-cap ok'><b>TRUE</b> a man riding a <u>horse</u> on a beach</div>"
            "<div class='tb-cap lie'><b>PLANTED LIE</b> a man riding a <mark>cow</mark> on a beach</div></div>")
    if step == 0:
        return pair + "<div class='tb-note'>Illustration of a FOIL pair: one object word swapped.</div>"
    if step == 1:
        return pair + ("<div class='tb-tiles'>" + big("10,000", "train photos") + big("1,500", "val photos")
                       + big("2,000", "test photos") + "</div>")
    return bars([("train → val", tn("foil_word_distance_train_val")),
                 ("train → test", tn("foil_word_distance_train_test"))], hi=0.5, highlight=("train → test",)) + \
        "<div class='tb-note'>How different the planted words are (0 = same mix). The test set is shifted.</div>"


MODEL_BOXES = [("📷 Photo", ""), ("EfficientNet-B0<br><small>frozen · 7×7 grid</small>", ""),
               ("💬 Words", ""), ("BiLSTM", ""),
               ("Cross-attention<br><small>each word looks at 49 photo cells</small>", "key"),
               ("Sentence head<br><small>is it false?</small>", "out"), ("Word head<br><small>which word?</small>", "out")]


def visual_model(step):
    return boxes(MODEL_BOXES, [2, 4, 5, 7][min(step, 3)]) + (
        "<div class='tb-note'>Loss = sentence BCE + 0.5 × word BCE</div>" if step >= 3 else "")


def visual_ablation(step):
    rows = [("text only (T0)", _abl("T0_eff")), ("photo only (I0)", _abl("I0_eff")),
            ("RNN (B0)", _abl("B0_eff")), ("LSTM (B1)", _abl("B1_eff")), ("BiLSTM, joined (B2)", _abl("B2_eff")),
            ("BiLSTM + attention (S1)", _abl("S1_eff")), ("S1 + noise", _abl("S1_noise_eff")),
            ("S1 + noise + dropout ★", _abl("S1_noisedrop_eff"))]
    hi = [("text only (T0)", "photo only (I0)"), ("RNN (B0)", "LSTM (B1)", "BiLSTM, joined (B2)"),
          ("BiLSTM + attention (S1)",), ("S1 + noise", "S1 + noise + dropout ★")][min(step, 3)]
    return bars(rows, lo=0.4, hi=0.9, highlight=hi, fmt="{:.3f}") + \
        "<div class='tb-note'>Validation macro F1, mean of 3 seeds where run.</div>"


def visual_shortcut(step):
    runs = [("joined (B2)", "B2_eff_seed13"), ("attention (S1)", "S1_eff_seed13"),
            ("S1 + noise", "S1_noise_eff_seed13"), ("S1 + noise + dropout ★", "S1_noisedrop_eff_seed13")]
    col = ["normal", "swapped photos", "blank photo", "blank photo"][min(step, 3)]
    hi = () if step < 3 else ("S1 + noise", "S1 + noise + dropout ★")
    return f"<div class='tb-note'><b>{col}</b></div>" + bars([(n, _short(r, col)) for n, r in runs],
                                                               lo=0.3, hi=0.9, highlight=hi)


def visual_efficiency(step):
    final = "S1_noisedrop_eff (final)"
    tiles = [big(f"{_eff(final, 'params_with_encoder') / 1e6:.2f} M", "parameters · limit 25 M"),
             big(f"{_eff(final, 'end_to_end_ms'):.0f} ms", "per photo on CPU · limit 100")]
    if step >= 1 and QUANT is not None:
        q = QUANT.set_index("model")
        tiles.append(big(f"{q.loc['final FP32', 'size_mb']:.2f} → {q.loc['final INT8 dynamic', 'size_mb']:.2f} MB",
                         "INT8: smaller …", "hi"))
        tiles.append(big(f"{q.loc['final FP32', 'head_ms']:.1f} → {q.loc['final INT8 dynamic', 'head_ms']:.1f} ms",
                         "… but slower here"))
    if step >= 2:
        tiles.append(big(f"{_eff('S1_mnv3', 'end_to_end_ms'):.0f} ms", "MobileNetV3: twice as fast", "hi"))
        tiles.append(big(f"{_eff('S1_mnv3', 'val_macro_f1'):.3f}", "F1 (final: "
                         f"{_eff(final, 'val_macro_f1'):.3f})"))
    return "<div class='tb-tiles'>" + "".join(tiles) + "</div>"


def visual_trust(step):
    out = ""
    if step >= 0:
        out += "<div class='tb-tiles'>" + big(f"{tn('ece_val_before'):.3f}", "ECE before") + \
            big(f"{tn('ece_val_after'):.3f}", f"ECE after ÷ T = {INFO['temperature']:.2f}", "hi") + "</div>"
    if step >= 1:
        out += zone_bar(T_PASS, T_FLAG)
    if step >= 2:
        out += "<div class='tb-tiles'>" + big(f"{tn('val_recall_on_false'):.3f}",
                                             "recall on lies (val) · target 0.90", "hi") + "</div>"
    return out


def visual_shift(step):
    rows = [("recall on lies · val", tn("val_recall_on_false")), ("recall on lies · test", tn("test_recall_on_false")),
            ("macro F1 · val", tn("val_macro_f1")), ("macro F1 · test", tn("test_macro_f1")),
            ("ECE · val", tn("ece_val_after")), ("ECE · test", tn("ece_test_after"))]
    shown = rows[: 2 * (min(step, 2) + 1)]
    return bars(shown, highlight=("recall on lies · test", "macro F1 · test", "ECE · test"))


def visual_failure(step):
    img = f"<img class='tb-img' src='{FAIL_A}'>" if FAIL_A else ""
    notes = ["", "<div class='tb-note'>“airplane” was planted here, but almost never in training.</div>",
             "<div class='tb-note'>4 of 6 failure cases: the planted word was rare or absent in training.</div>"]
    return img + notes[min(step, 2)]


SCENES = [
    {"short": "Title", "title": "SecondLook", "hero": True,
     "steps": ["Does the photo description tell the truth? A second look, sentence by sentence."],
     "visual": lambda s: "<div class='tb-cover'>✓ <span>!</span> ?</div>"},
    {"short": "The problem", "title": "One wrong word",
     "steps": ["Blind and low-vision users hear AI-written photo descriptions.",
               "Sometimes one object word is wrong, and the listener cannot see it.",
               "SecondLook checks every sentence against the photo: <b>read aloud</b>, <b>warn</b> or <b>not sure</b>."],
     "visual": visual_problem},
    {"short": "The data", "title": "FOIL-COCO",
     "steps": ["Every true caption has a twin with one object word swapped for a lie.",
               "Split by photo, so no photo is in two splits.",
               "The official test file plants different words: it is a shifted test set."],
     "visual": visual_data},
    {"short": "The model", "title": "How it looks",
     "steps": ["The photo becomes a 7×7 grid of features from a frozen EfficientNet-B0.",
               "The words go through a BiLSTM.",
               "Cross-attention: every word looks for itself in the photo.",
               "Two answers: is the sentence false, and which word is wrong."],
     "visual": visual_model},
    {"short": "What mattered", "title": "What mattered",
     "steps": ["Text alone already gets far; the photo alone is near chance.",
               "RNN, LSTM, BiLSTM: memory and both directions help a little.",
               "Attention on the photo grid, versus just joining features.",
               "Training noise and dropping the photo now and then."],
     "visual": visual_ablation},
    {"short": "Does it use the photo?", "title": "Does it really look?",
     "steps": ["Normal photos.", "Give each sentence the wrong photo: scores drop, so the photo is used.",
               "Show a blank photo.",
               "Noise alone breaks without a photo; noise + dropout copes. That is our final model."],
     "visual": visual_shortcut},
    {"short": "Small and fast", "title": "Small and fast",
     "steps": ["Well inside the brief's limits.",
               "INT8 quantization shrinks it but is slower on this CPU.",
               "A smaller photo encoder halves the time for a small loss."],
     "visual": visual_efficiency},
    {"short": "Can you trust it?", "title": "Can you trust its confidence?",
     "steps": ["Temperature scaling, fitted on validation, makes confidence honest.",
               "Two thresholds make three answers; the middle band is “not sure”.",
               "On validation it warns about 9 in 10 lies."],
     "visual": visual_trust},
    {"short": "The shifted test", "title": "The honest part",
     "steps": ["On the shifted test set it catches far fewer lies.",
               "Macro F1 drops below the 0.75 target.",
               "And its confidence is less honest there."],
     "visual": visual_shift},
    {"short": "Why it fails", "title": "Why it fails",
     "steps": ["The model said “read aloud” to this lie.",
               "It learned which words are usually planted, not only what is in the photo.",
               "The fix: balance planted words in training."],
     "visual": visual_failure},
    {"short": "Your turn", "title": "Your turn", "hero": True,
     "steps": ["Open <b>Your turn</b> to play against the model, <b>Live</b> to watch it check the test set, "
               "and <b>Lab</b> to move the thresholds yourself."],
     "visual": lambda s: "<div class='tb-cover'>?</div>"},
]


def tour_html(si, st):
    sc = SCENES[si]
    steps = "".join(f"<li class='{'now' if i == st else ('past' if i < st else 'future')}'>{t}</li>"
                    for i, t in enumerate(sc["steps"]))
    dots = "".join(f"<span class='{'on' if i == si else ''}'></span>" for i in range(len(SCENES)))
    hero = " hero" if sc.get("hero") else ""
    return (f"<div class='tb-stage{hero}' key='{si}-{st}'>"
            f"<div class='tb-left'><div class='tb-kicker'>{si + 1:02d} · {html.escape(sc['short'])}</div>"
            f"<h2 class='tb-title'>{sc['title']}</h2><ol class='tb-steps'>{steps}</ol></div>"
            f"<div class='tb-right'>{sc['visual'](st)}</div></div>"
            f"<div class='tb-dots'>{dots}<em>{si + 1} / {len(SCENES)} · ← → or space</em></div>")


def tour_move(si, st, delta):
    st += delta
    if st >= len(SCENES[si]["steps"]):
        si, st = min(si + 1, len(SCENES) - 1), (0 if si + 1 < len(SCENES) else st - 1)
    elif st < 0:
        if si > 0:
            si -= 1
            st = len(SCENES[si]["steps"]) - 1
        else:
            st = 0
    return si, st, tour_html(si, st), gr.update(value=si)


def build_tour():
    si, st = gr.State(0), gr.State(0)
    stage = gr.HTML(tour_html(0, 0), elem_id="tour-stage")
    with gr.Row(elem_id="tour-controls"):
        back = gr.Button("← Back", elem_id="tour-back", scale=1)
        jump = gr.Dropdown([(f"{i + 1}. {s['short']}", i) for i, s in enumerate(SCENES)], value=0,
                           show_label=False, container=False, scale=2, elem_id="tour-jump")
        nxt = gr.Button("Next →", variant="primary", elem_id="tour-next", scale=1)
    back.click(lambda a, b: tour_move(a, b, -1), [si, st], [si, st, stage, jump], show_progress="hidden")
    nxt.click(lambda a, b: tour_move(a, b, 1), [si, st], [si, st, stage, jump], show_progress="hidden")
    jump.input(lambda j: (j, 0, tour_html(j, 0)), jump, [si, st, stage], show_progress="hidden")


TOUR_JS = """
() => {
  // the dashboard is designed for the light theme: switch dark-mode browsers to it
  const u = new URL(window.location.href);
  if (u.searchParams.get('__theme') !== 'light') { u.searchParams.set('__theme', 'light'); window.location.replace(u.href); return; }
  document.addEventListener('keydown', (e) => {
    const t = e.target.tagName;
    if (t === 'INPUT' || t === 'TEXTAREA' || e.target.isContentEditable) return;
    const next = document.querySelector('#tour-next'), back = document.querySelector('#tour-back');
    if (!next || next.offsetParent === null) return;           // tour tab not visible
    if (e.key === 'ArrowRight' || e.key === ' ' || e.key === 'PageDown') { e.preventDefault(); next.click(); }
    if (e.key === 'ArrowLeft' || e.key === 'PageUp') { e.preventDefault(); back.click(); }
  });
  // replay chart animations whenever a chart is redrawn or its tab comes into view
  const SEL = '.ch-card, .kp-grid, .fc-grid, .mc-grid, .mc-hero, .tb-stage, .lv-tiles, .fl, .gm-reveal';
  const seen = new WeakMap();
  const replay = (el) => el.getAnimations({ subtree: true }).forEach((a) => { a.cancel(); a.play(); });
  let timer = null;
  const scan = () => {
    timer = null;
    document.querySelectorAll(SEL).forEach((el) => {
      if (el.parentElement && el.parentElement.closest(SEL)) return;   // only outermost
      const visible = el.offsetParent !== null;
      const key = visible ? el.innerHTML.length + ':' + el.innerHTML.slice(0, 400) : '';
      const before = seen.get(el);
      seen.set(el, key);
      if (visible && key !== before) replay(el);
    });
  };
  new MutationObserver(() => { if (!timer) timer = setTimeout(scan, 30); })
    .observe(document.body, { childList: true, subtree: true, characterData: true, attributes: true,
                              attributeFilter: ['style', 'class', 'hidden'] });
  setTimeout(scan, 300);
}
"""

# ================================================================== YOUR TURN ====
GAME = _csv(DEMO / "app" / "game" / "game.csv")


def build_game(checker, heat_overlay):
    if GAME is None or GAME.empty:
        gr.HTML("<div class='sl-empty'>Game photos not exported yet: run <code>tools/export_demo_data.py</code> "
                "in Colab.</div>")
        return
    n = len(GAME)

    def board(g):
        return (f"<div class='gm-board'><div><span>photo</span><b>{min(g['i'] + 1, n)}/{n}</b></div>"
                f"<div class='you'><span>you</span><b>{g['you']}</b></div>"
                f"<div class='bot'><span>SecondLook</span><b>{g['bot']}</b></div></div>")

    def show(g):
        """-> state, board, photo, sentence, question, reveal, heat, yes, no, next (one order everywhere)"""
        r = GAME.iloc[g["i"]]
        img = Image.open(DEMO / "app" / "game" / r.file).convert("RGB")
        return (g, board(g), gr.update(value=img, visible=True), f"<div class='gm-say'>“{html.escape(r.caption)}”</div>",
                "<div class='gm-q'>Does this sentence match the photo?</div>", "", gr.update(value=None, visible=False),
                gr.update(visible=True), gr.update(visible=True), gr.update(visible=False))

    def answer(g, says_false):
        if g["answered"]:
            return (g, *([gr.update()] * 9))
        r = GAME.iloc[g["i"]]
        img = Image.open(DEMO / "app" / "game" / r.file).convert("RGB")
        s = checker.check(img, r.caption)["sentences"][0]
        truth_false = int(r.label) == 1
        you_ok = says_false == truth_false
        bot = s["answer"]
        bot_ok = bot != "not sure" and (bot == "warn") == truth_false
        g = {**g, "answered": True, "you": g["you"] + you_ok, "bot": g["bot"] + bot_ok}
        words = [html.escape(w) for w in s["words"]]
        if bot != "read aloud" and words:
            words[s["flagged_index"]] = f"<mark>{words[s['flagged_index']]}</mark>"
        truth = (f"✗ A planted lie: <b>{html.escape(r.wrong_word)}</b> is not in the photo." if truth_false
                 else "✓ This sentence is true.")
        verdict = "✓ right" if bot_ok else ("– no point" if bot == "not sure" else "✗ wrong")
        reveal = (f"<div class='gm-reveal'><div class='gm-truth {'lie' if truth_false else 'ok'}'>{truth}</div>"
                  f"<div class='gm-row'><span>you</span>{'✓ right' if you_ok else '✗ wrong'}</div>"
                  f"<div class='gm-row'><span>SecondLook</span>{chip(bot)} {100 * s['confidence']:.0f}% · "
                  f"{verdict}</div><div class='gm-words'>{' '.join(words)}</div>"
                  "<div class='tb-note'>Heat map: where it looked for the highlighted word.</div></div>")
        heat = heat_overlay(img, s["attention"]) if s["attention"] is not None else None
        return (g, board(g), gr.update(), gr.update(), "", reveal, gr.update(value=heat, visible=heat is not None),
                gr.update(visible=False), gr.update(visible=False), gr.update(visible=True))

    def next_photo(g):
        g = {**g, "i": g["i"] + 1, "answered": False}
        if g["i"] < n:
            return show(g)
        you, bot = g["you"], g["bot"]
        msg = "You beat it!" if you > bot else ("A draw." if you == bot else "SecondLook wins this time.")
        end = (f"<div class='gm-end'><div class='gm-end-t'>{msg}</div>"
               f"<div class='gm-board big'><div class='you'><span>you</span><b>{you}/{n}</b></div>"
               f"<div class='bot'><span>SecondLook</span><b>{bot}/{n}</b></div></div>"
               "<div class='tb-note'>“Not sure” scores no point: the model chose to ask for help.</div></div>")
        return (g, "", gr.update(visible=False), end, "", "", gr.update(visible=False), gr.update(visible=False),
                gr.update(visible=False),
                gr.update(visible=False))

    first = show({"i": 0, "you": 0, "bot": 0, "answered": False})
    state = gr.State(first[0])
    with gr.Row(equal_height=False):
        with gr.Column(scale=5):
            brd = gr.HTML(first[1])
            photo = gr.Image(first[2]["value"], show_label=False, interactive=False, height=380)
        with gr.Column(scale=5):
            say = gr.HTML(first[3])
            q = gr.HTML(first[4])
            with gr.Row():
                yes = gr.Button("✓ It matches", variant="secondary", elem_classes="gm-btn")
                no = gr.Button("✗ Something is wrong", variant="primary", elem_classes="gm-btn")
            reveal = gr.HTML()
            heat = gr.Image(show_label=False, interactive=False, height=260, visible=False)
            nxt = gr.Button("Next photo →", variant="primary", visible=False)
            again = gr.Button("↺ Start again", size="sm")
    outs = [state, brd, photo, say, q, reveal, heat, yes, no, nxt]
    yes.click(lambda g: answer(g, False), state, outs, show_progress="minimal")
    no.click(lambda g: answer(g, True), state, outs, show_progress="minimal")
    nxt.click(next_photo, state, outs, show_progress="hidden")
    again.click(lambda: show({"i": 0, "you": 0, "bot": 0, "answered": False}), None, outs, show_progress="hidden")


# ======================================================================= LIVE ====
PREDS = {s: _csv(DEMO / "results" / f"demo_preds_{s}.csv") for s in ["val", "test"]}
SPLIT_NAMES = {"Shifted test": "test", "Validation": "val"}


def live_tiles(n, total, c):
    lies = max(c["lies"], 1)
    tile = lambda cls, v, l: f"<div class='sl-tile {cls}'><div class='sl-n'>{v}</div><div class='sl-l'>{l}</div></div>"
    return ("<div class='lv-tiles'>" + tile("time", f"{n:,}", f"of {total:,} checked")
            + tile("ok", c["read aloud"], "read aloud") + tile("warn", c["warn"], "warn")
            + tile("unsure", c["not sure"], "not sure")
            + tile("ok", f"{100 * c['caught'] / lies:.0f}%", "lies warned")
            + tile("warn", f"{100 * c['missed'] / lies:.0f}%", "lies read aloud") + "</div>")


def sparkline(hist, w=760, h=150):
    if len(hist) < 2:
        return f"<svg viewBox='0 0 {w} {h}' class='lv-spark'></svg>"
    n = len(hist)

    def path(key):
        pts = " ".join(f"{8 + (w - 16) * i / (n - 1):.1f},{h - 18 - (h - 36) * v[key]:.1f}" for i, v in enumerate(hist))
        return pts
    grid = "".join(f"<line x1='8' x2='{w - 8}' y1='{h - 18 - (h - 36) * y}' y2='{h - 18 - (h - 36) * y}' "
                   f"class='g'/><text x='{w - 6}' y='{h - 21 - (h - 36) * y}' class='t'>{y:.1f}</text>"
                   for y in (0.0, 0.5, 1.0))
    return (f"<svg viewBox='0 0 {w} {h}' class='lv-spark'>{grid}"
            f"<polyline points='{path('acc')}' class='a'/><polyline points='{path('rec')}' class='r'/>"
            f"<text x='10' y='14' class='k a'>accuracy when it answers</text>"
            f"<text x='210' y='14' class='k r'>lies warned</text></svg>")


def ticker(rows):
    items = []
    for r, ans in rows:
        right = (ans == "warn") == (r.label == 1) if ans != "not sure" else None
        mark = "" if right is None else ("<i class='ok'>✓</i>" if right else "<i class='bad'>✗</i>")
        items.append(f"<div class='lv-item'>{chip(ans)}<span class='lv-cap'>{html.escape(r.caption)}</span>"
                     f"<span class='lv-truth'>{'lie' if r.label == 1 else 'true'}</span>{mark}</div>")
    return "<div class='lv-ticker'>" + "".join(items) + "</div>"


def live_run(split_name, speed):
    df = PREDS[SPLIT_NAMES[split_name]]
    if df is None:
        yield "<div class='sl-empty'>Predictions not exported yet.</div>", "", ""
        return
    df = df.sample(frac=1, random_state=0).reset_index(drop=True)
    ans = answer_of(df.p.to_numpy())
    step, pause = {"Steady": (8, 0.06), "Fast": (40, 0.04), "Instant": (len(df), 0)}[speed]
    c = {"read aloud": 0, "warn": 0, "not sure": 0, "lies": 0, "caught": 0, "missed": 0, "answered": 0, "right": 0}
    hist, total = [], len(df)
    for start in range(0, total, step):
        chunk = df.iloc[start:start + step]
        a = ans[start:start + step]
        for r, x in zip(chunk.itertuples(), a):
            c[x] += 1
            if r.label == 1:
                c["lies"] += 1
                c["caught"] += x == "warn"
                c["missed"] += x == "read aloud"
            if x != "not sure":
                c["answered"] += 1
                c["right"] += (x == "warn") == (r.label == 1)
        n = start + len(chunk)
        hist.append({"acc": c["right"] / max(c["answered"], 1), "rec": c["caught"] / max(c["lies"], 1)})
        if speed == "Instant" or n == total or len(hist) % 2 == 0:
            last = list(zip(df.iloc[max(0, n - 6):n].itertuples(), ans[max(0, n - 6):n]))[::-1]
            yield live_tiles(n, total, c), sparkline(hist[-300:] if speed != "Instant" else hist), ticker(last)
        if pause:
            time.sleep(pause)


def build_live():
    if all(v is None for v in PREDS.values()):
        gr.HTML("<div class='sl-empty'>Predictions not exported yet: run <code>tools/export_demo_data.py</code> "
                "in Colab.</div>")
        return
    with gr.Row():
        split = gr.Radio(list(SPLIT_NAMES), value="Shifted test", show_label=False, scale=2)
        speed = gr.Radio(["Steady", "Fast", "Instant"], value="Fast", show_label=False, scale=2)
        run = gr.Button("▶ Run", variant="primary", scale=1)
        stop = gr.Button("■ Stop", scale=1)
    tiles = gr.HTML(live_tiles(0, 0, {"read aloud": 0, "warn": 0, "not sure": 0, "lies": 0, "caught": 0,
                                       "missed": 0}))
    spark = gr.HTML(sparkline([]))
    tick = gr.HTML()
    ev = run.click(live_run, [split, speed], [tiles, spark, tick], show_progress="hidden")
    stop.click(None, None, None, cancels=[ev])


# ======================================================================== LAB ====
def lab_stats(df, t_pass, t_flag):
    lo, hi = min(t_pass, t_flag), max(t_pass, t_flag)
    a = answer_of(df.p.to_numpy(), lo, hi)
    lie = df.label.to_numpy() == 1
    share = lambda mask, x: float(np.mean(a[mask] == x)) if mask.any() else 0.0
    answered = a != "not sure"
    right = ((a == "warn") == lie)[answered]
    return {"lies_warned": share(lie, "warn"), "lies_read": share(lie, "read aloud"),
            "true_warned": share(~lie, "warn"), "not_sure": float(np.mean(~answered)),
            "acc": float(right.mean()) if right.size else 0.0,
            "flow": {k: [share(~lie, x) for x in ("read aloud", "not sure", "warn")] for k in ["true"]}
            | {"lie": [share(lie, x) for x in ("read aloud", "not sure", "warn")]}}, lo, hi


def histogram(df, lo, hi, w=760, h=230, bins=40):
    edges = np.linspace(0, 1, bins + 1)
    top, base = 22, h - 26
    out = [f"<rect x='8' y='{top}' width='{(w - 16) * lo:.1f}' height='{base - top}' class='z-ok'/>",
           f"<rect x='{8 + (w - 16) * lo:.1f}' y='{top}' width='{(w - 16) * (hi - lo):.1f}' "
           f"height='{base - top}' class='z-ns'/>",
           f"<rect x='{8 + (w - 16) * hi:.1f}' y='{top}' width='{(w - 16) * (1 - hi):.1f}' "
           f"height='{base - top}' class='z-warn'/>"]
    series = []
    for lab in (0, 1):
        c, _ = np.histogram(df.p[df.label == lab], edges)
        series.append(np.sqrt(c / max(c.sum(), 1)))
    peak = max(s.max() for s in series) or 1
    bw = (w - 16) / bins
    for lab, s in enumerate(series):
        for i, v in enumerate(s):
            bh = (base - top) * v / peak
            x = 8 + i * bw + (bw / 2 if lab else 0)
            out.append(f"<rect x='{x:.1f}' y='{base - bh:.1f}' width='{bw / 2 - 1:.1f}' height='{bh:.1f}' "
                       f"class='{'b-lie' if lab else 'b-true'}'/>")
    for t, cls in ((T_PASS, "frozen"), (T_FLAG, "frozen"), (lo, "live"), (hi, "live")):
        x = 8 + (w - 16) * t
        out.append(f"<line x1='{x:.1f}' x2='{x:.1f}' y1='{top - 6}' y2='{base}' class='{cls}'/>")
    out.append(f"<text x='8' y='{h - 8}' class='t'>p(false) 0</text><text x='{w - 8}' y='{h - 8}' "
               f"class='t' text-anchor='end'>1</text>")
    out.append("<text x='10' y='14' class='k true'>■ true sentences</text>"
               "<text x='150' y='14' class='k lie'>■ planted lies</text>"
               "<text x='270' y='14' class='k'>┆ frozen thresholds   │ yours</text>")
    return f"<svg viewBox='0 0 {w} {h}' class='lab-hist'>{''.join(out)}</svg>"


def flow_bars(flow):
    rows = []
    for name, key in (("True sentences", "true"), ("Planted lies", "lie")):
        segs = "".join(f"<div class='fl-{c}' style='width:{100 * v:.1f}%'>{'' if v < 0.06 else f'{100 * v:.0f}%'}</div>"
                       for c, v in zip(("ok", "ns", "warn"), flow[key]))
        rows.append(f"<div class='fl-row'><div class='fl-lab'>{name}</div><div class='fl-track'>{segs}</div></div>")
    return "<div class='fl'>" + "".join(rows) + \
        "<div class='fl-key'><span class='fl-ok'>read aloud</span><span class='fl-ns'>not sure</span>" \
        "<span class='fl-warn'>warn</span></div></div>"


def lab_update(split_name, t_pass, t_flag):
    df = PREDS[SPLIT_NAMES[split_name]]
    if df is None:
        return "<div class='sl-empty'>Predictions for this split not exported yet.</div>", "", ""
    s, lo, hi = lab_stats(df, t_pass, t_flag)
    tile = lambda cls, v, l: f"<div class='sl-tile {cls}'><div class='sl-n'>{v}</div><div class='sl-l'>{l}</div></div>"
    tiles = ("<div class='lv-tiles'>" + tile("ok", f"{100 * s['lies_warned']:.0f}%", "lies warned")
             + tile("warn", f"{100 * s['lies_read']:.0f}%", "lies read aloud")
             + tile("warn", f"{100 * s['true_warned']:.0f}%", "true sentences warned")
             + tile("unsure", f"{100 * s['not_sure']:.0f}%", "not sure")
             + tile("time", f"{100 * s['acc']:.0f}%", "right when it answers") + "</div>")
    return tiles, histogram(df, lo, hi), flow_bars(s["flow"])


def build_lab():
    if all(v is None for v in PREDS.values()):
        gr.HTML("<div class='sl-empty'>Predictions not exported yet: run <code>tools/export_demo_data.py</code> "
                "in Colab.</div>")
        return
    with gr.Row():
        split = gr.Radio(list(SPLIT_NAMES), value="Validation", show_label=False, scale=2)
        reset = gr.Button("↺ Frozen thresholds", scale=1)
    with gr.Row():
        tp = gr.Slider(0, 1, value=round(T_PASS, 3), step=0.005, label="Read aloud below")
        tf = gr.Slider(0, 1, value=round(T_FLAG, 3), step=0.005, label="Warn above")
    first = lab_update("Validation", T_PASS, T_FLAG)
    tiles = gr.HTML(first[0])
    hist = gr.HTML(first[1])
    flow = gr.HTML(first[2])
    gr.HTML("<div class='tb-note lab-note'>For exploring only. The model's thresholds were fixed on validation and "
            "are not changed by this page.</div>")
    ins, outs = [split, tp, tf], [tiles, hist, flow]
    for comp in (tp, tf):
        comp.input(lab_update, ins, outs, show_progress="hidden", trigger_mode="always_last")
    split.change(lab_update, ins, outs, show_progress="hidden")
    reset.click(lambda s: (round(T_PASS, 3), round(T_FLAG, 3), *lab_update(s, T_PASS, T_FLAG)), split,
                [tp, tf, *outs], show_progress="hidden")


# ======================================================================== CSS ====
CSS = f"""
/* tour */
#tour-stage {{ min-height: 520px; }}
.tb-stage {{ display:grid; grid-template-columns: 1fr 1.15fr; gap: 28px; background:{NAVY}; border-radius: 10px;
  padding: 34px 38px; min-height: 470px; animation: tb-in .35s ease; }}
.tb-stage.hero {{ grid-template-columns: 1.4fr 1fr; align-items:center; }}
@keyframes tb-in {{ from {{ opacity:.0; transform: translateY(6px); }} to {{ opacity:1; transform:none; }} }}
.tb-stage * {{ color: {ICE} !important; }}
.tb-kicker {{ font-family: Oswald, Impact, sans-serif; letter-spacing:.14em; text-transform:uppercase;
  font-size:.85rem; opacity:.7; }}
.tb-title {{ font-family: Oswald, Impact, sans-serif !important; font-size: 3rem !important; line-height:1.05;
  margin: 6px 0 18px !important; color:{YELLOW} !important; text-transform: uppercase; }}
.tb-stage.hero .tb-title {{ font-size: 5rem !important; }}
.tb-steps {{ list-style:none; padding:0; margin:0; }}
.tb-steps li {{ font-size: 1.2rem; line-height:1.45; margin: 0 0 14px; padding-left: 16px;
  border-left: 3px solid transparent; transition: opacity .3s; }}
.tb-steps li.now {{ border-left-color:{YELLOW}; animation: tb-in .4s ease; }}
.tb-steps li.past {{ opacity:.45; }}
.tb-steps li.future {{ display:none; }}
.tb-steps b {{ color:{YELLOW} !important; }}
.tb-right {{ display:flex; flex-direction:column; justify-content:center; gap: 14px; }}
.tb-dots {{ display:flex; gap:6px; align-items:center; margin: 10px 2px; }}
.tb-dots span {{ width: 26px; height: 5px; border-radius: 3px; background: {LINE}; }}
.tb-dots span.on {{ background: {YELLOW}; }}
.tb-dots em {{ margin-left:auto; font-style:normal; font-size:.8rem; color:{WHITE} !important; }}
.tb-cover {{ font-family: Oswald, Impact, sans-serif; font-size: 8rem; color:{YELLOW} !important; text-align:center;
  letter-spacing:.2em; }}
.tb-cover span {{ color:{YELLOW} !important; }}
.tb-note {{ font-size:.85rem; opacity:.75; }}
.tb-dim {{ opacity:.5; }}
.tb-bars {{ display:flex; flex-direction:column; gap: 9px; }}
.tb-row {{ display:grid; grid-template-columns: 190px 1fr 56px; gap: 10px; align-items:center; font-size:.92rem; }}
.tb-track {{ background: rgba(255,255,255,.08); border-radius: 3px; height: 22px; }}
.tb-bar {{ background:{SOFT}; height:100%; border-radius:3px; animation: tb-grow .7s ease; transform-origin:left; }}
.tb-row.hi .tb-bar {{ background:{YELLOW}; }}
.tb-row.hi .tb-lab, .tb-row.hi .tb-val {{ color:{YELLOW} !important; font-weight:600; }}
@keyframes tb-grow {{ from {{ transform: scaleX(0); }} to {{ transform: scaleX(1); }} }}
.tb-val {{ font-family: Oswald, Impact, sans-serif; text-align:right; font-size:1.05rem; }}
.tb-tiles {{ display:grid; grid-template-columns: repeat(2, 1fr); gap: 10px; }}
.tb-big {{ background: rgba(255,255,255,.07); border-radius: 8px; padding: 14px 16px; animation: tb-in .4s ease; }}
.tb-big.hi {{ background:{YELLOW}; }}
.tb-big.hi * {{ color:{NAVY} !important; }}
.tb-big-v {{ font-family: Oswald, Impact, sans-serif; font-size: 2.1rem; line-height:1.1; }}
.tb-big-l {{ font-size:.85rem; opacity:.8; }}
.tb-phone {{ background:{WHITE}; border-radius: 18px; padding: 18px 20px; max-width: 420px; margin:auto; }}
.tb-phone * {{ color:{NAVY} !important; }}
.tb-phone-top {{ font-size:.8rem; opacity:.6; margin-bottom: 8px; }}
.tb-say {{ font-size: 1.35rem; line-height:1.4; }}
.tb-say mark {{ background:{YELLOW}; padding: 0 4px; border-radius:3px; }}
.tb-verdict {{ margin-top: 12px; }}
.tb-pair {{ display:flex; flex-direction:column; gap:10px; }}
.tb-cap {{ background: rgba(255,255,255,.08); padding: 12px 14px; border-radius: 8px; font-size: 1.1rem; }}
.tb-cap b {{ display:block; font-size:.75rem; letter-spacing:.1em; opacity:.7; }}
.tb-cap.lie {{ border-left: 4px solid {YELLOW}; }}
.tb-cap mark {{ background:{YELLOW}; color:{NAVY} !important; padding: 0 4px; border-radius:3px; }}
.tb-flow {{ display:grid; grid-template-columns: 1fr 1fr; gap: 10px; }}
.tb-box {{ border: 1px dashed rgba(255,255,255,.25); border-radius: 8px; padding: 12px; text-align:center;
  opacity: .15; transition: all .4s; font-size: 1.05rem; }}
.tb-box.on {{ opacity:1; border-style: solid; background: rgba(255,255,255,.07); }}
.tb-box.key {{ grid-column: span 2; }}
.tb-box.key.on {{ background:{YELLOW}; }}
.tb-box.key.on * {{ color:{NAVY} !important; }}
.tb-box small {{ opacity:.75; }}
.tb-img {{ width:100%; border-radius: 8px; background:{WHITE}; }}
.tz {{ position:relative; display:flex; height: 46px; border-radius: 6px; overflow:visible; margin-top: 18px;
  font-family: Oswald, Impact, sans-serif; font-size:.8rem; letter-spacing:.08em; }}
.tz > div {{ display:flex; align-items:center; justify-content:center; overflow:hidden; white-space:nowrap; }}
.tz-ok {{ background:{SOFT}; border-radius: 6px 0 0 6px; }}
.tz-ns {{ background:{GREY}; }}
.tz-warn {{ background:{YELLOW}; border-radius: 0 6px 6px 0; }}
.tz-warn {{ color:{NAVY} !important; }}
.tz .tz-mark {{ position:absolute; top:-18px; transform: translateX(-50%); font-size:.75rem; }}
.tz-axis {{ display:flex; justify-content:space-between; font-size:.75rem; opacity:.7; margin-top: 4px; }}
#tour-controls button {{ font-family: Oswald, Impact, sans-serif; letter-spacing:.1em; text-transform:uppercase; }}

/* game */
.gm-board {{ display:flex; gap: 8px; }}
.gm-board > div {{ flex:1; background:{MIST}; border-radius: 8px; padding: 8px 12px; }}
.gm-board span {{ display:block; font-size:.72rem; text-transform:uppercase; letter-spacing:.1em; opacity:.7; }}
.gm-board b {{ font-family: Oswald, Impact, sans-serif; font-size: 1.9rem; }}
.gm-board .you {{ background:{YELLOW}; }}
.gm-board .bot {{ background:{NAVY}; }}
.gm-board .bot * {{ color:{ICE} !important; }}
.gm-board.big b {{ font-size: 3rem; }}
.gm-say {{ font-size: 1.6rem; line-height: 1.35; background:{WHITE}; border-radius: 10px; padding: 18px 20px;
  border-left: 6px solid {NAVY}; }}
.gm-q {{ margin: 10px 2px; font-size: 1rem; color:{WHITE} !important; }}
.gm-btn {{ font-size: 1.1rem !important; padding: 14px !important; }}
.gm-reveal {{ background:{WHITE}; border-radius: 10px; padding: 14px 18px; animation: tb-in .35s ease; }}
.gm-truth {{ font-size: 1.2rem; font-weight: 600; margin-bottom: 8px; }}
.gm-truth.lie {{ background:{YELLOW}; padding: 6px 10px; border-radius: 6px; }}
.gm-row {{ margin: 6px 0; }}
.gm-row span {{ display:inline-block; min-width: 100px; font-family: Oswald, Impact, sans-serif;
  text-transform: uppercase; letter-spacing:.08em; }}
.gm-words {{ margin-top: 8px; font-size: 1.05rem; }}
.gm-words mark {{ background:{YELLOW}; padding: 0 4px; border-radius: 3px; }}
.gm-end {{ background:{WHITE}; border-radius: 10px; padding: 24px; text-align:center; }}
.gm-end-t {{ font-family: Oswald, Impact, sans-serif; font-size: 2.6rem; text-transform: uppercase; }}

/* live + lab */
.lab-note {{ color:{WHITE} !important; opacity: 1; }}
.lv-tiles {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr)); gap: 8px; }}
.lv-tiles .sl-tile {{ transition: background .3s; }}
.lv-spark, .lab-hist {{ width:100%; background:{WHITE}; border-radius: 10px; margin-top: 10px; }}
.lv-spark .g, .lab-hist .g {{ stroke:{LINE}; }}
.lv-spark .t, .lab-hist .t {{ font-size: 11px; fill:{NAVY}; text-anchor:end; }}
.lab-hist .t {{ text-anchor:start; }}
.lv-spark polyline {{ fill:none; stroke-width: 3; }}
.lv-spark .a {{ stroke:{NAVY}; fill:{NAVY}; }}
.lv-spark .r {{ stroke:{LIME_DARK}; fill:{LIME_DARK}; }}
.lv-spark polyline.a, .lv-spark polyline.r {{ fill:none; }}
.lv-spark .k, .lab-hist .k {{ font-size: 12px; font-family: Inter, sans-serif; fill:{NAVY}; }}
.lab-hist .k.true {{ fill:{NAVY}; }} .lab-hist .k.lie {{ fill:{LIME_DARK}; }}
.lv-ticker {{ display:flex; flex-direction:column; gap: 6px; margin-top: 10px; }}
.lv-item {{ display:flex; align-items:center; gap: 10px; background:{WHITE}; border-radius: 8px; padding: 8px 12px;
  animation: tb-in .3s ease; }}
.lv-item:first-child {{ box-shadow: 0 0 0 2px {YELLOW}; }}
.lv-cap {{ flex:1; }}
.lv-truth {{ font-size:.75rem; text-transform:uppercase; letter-spacing:.08em; opacity:.6; }}
.lv-item i {{ font-style:normal; font-weight:700; width: 18px; }}
.lab-hist .z-ok {{ fill:{NAVY}; opacity:.07; }} .lab-hist .z-ns {{ fill:{GREY}; opacity:.18; }}
.lab-hist .z-warn {{ fill:{YELLOW}; opacity:.35; }}
.lab-hist .b-true {{ fill:{NAVY}; }} .lab-hist .b-lie {{ fill:{LIME_DARK}; }}
.lab-hist line.frozen {{ stroke:{NAVY}; stroke-dasharray: 4 3; stroke-width: 1.5; }}
.lab-hist line.live {{ stroke:{NAVY}; stroke-width: 3; }}
.fl {{ background:{WHITE}; border-radius: 10px; padding: 14px 16px; margin-top: 10px; }}
.fl-row {{ display:grid; grid-template-columns: 140px 1fr; gap: 10px; align-items:center; margin: 6px 0; }}
.fl-track {{ display:flex; height: 30px; border-radius: 6px; overflow:hidden; }}
.fl-track > div {{ display:flex; align-items:center; justify-content:center; font-size:.85rem; font-weight:600;
  transition: width .25s ease; }}
.fl-ok {{ background:{NAVY}; color:{ICE} !important; }} .fl-ns {{ background:{GREY}; color:{WHITE} !important; }}
.fl-warn {{ background:{YELLOW}; color:{NAVY} !important; }}
.fl-key {{ display:flex; gap: 8px; margin-top: 8px; font-size:.8rem; }}
.fl-key span {{ padding: 2px 8px; border-radius: 4px; }}
"""
