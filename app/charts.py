"""Animated HTML/SVG charts and cards for the Results and Model card tabs (no JavaScript needed).

Every chart is plain HTML or SVG with CSS animations, so bars grow, lines draw and points pop in
whenever a tab is opened. Numbers come from results/*.csv; nothing is computed differently from there.
"""
import base64
import html
import io
import re
from pathlib import Path

import numpy as np
from markdown_it import MarkdownIt
from PIL import Image, ImageChops

from extras import GREY, ICE, LIME_DARK, LINE, MIST, NAVY, SOFT, WHITE, YELLOW

MD = MarkdownIt("commonmark").enable("table")


def fmt(v, digits=3):
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{digits}f}"


def card(inner, title="", note="", cls=""):
    head = f"<div class='ch-title'>{title}</div>" if title else ""
    foot = f"<div class='ch-note'>{note}</div>" if note else ""
    return f"<div class='ch-card {cls}'>{head}{inner}{foot}</div>"


# ------------------------------------------------------------ horizontal bars ----
def hbars(rows, lo=0.0, hi=1.0, highlight=(), digits=3, err=None):
    """rows: (label, value). err: {label: std} drawn as a whisker."""
    out = []
    for i, (label, v) in enumerate(rows):
        if v is None:
            continue
        w = 100 * (v - lo) / (hi - lo)
        e = (err or {}).get(label)
        whisk = ""
        if e:
            a, b = 100 * (v - e - lo) / (hi - lo), 100 * (v + e - lo) / (hi - lo)
            whisk = f"<div class='hb-err' style='left:{a:.1f}%;width:{b - a:.1f}%'></div>"
        out.append(f"<div class='hb-row{' hi' if label in highlight else ''}' style='--d:{i * 70}ms'>"
                   f"<div class='hb-lab'>{html.escape(label)}</div><div class='hb-track'>"
                   f"<div class='hb-bar' style='width:{max(w, 0.8):.1f}%'></div>{whisk}</div>"
                   f"<div class='hb-val'>{fmt(v, digits)}{f'<small> ±{e:.3f}</small>' if e else ''}</div></div>")
    return f"<div class='hb'>{''.join(out)}</div>"


# -------------------------------------------------------------- grouped bars ----
def vbars(cats, series, colors, lo=0.0, hi=1.0, w=900, h=330, digits=2, legend=None):
    """cats: x labels. series: {name: [values]} drawn side by side, growing from the bottom."""
    left, right, top, base = 44, 12, 24, h - 74
    n, k = len(cats), len(series)
    slot = (w - left - right) / n
    bw = slot * 0.78 / k
    out = []
    for y in np.linspace(lo, hi, 5):
        py = base - (base - top) * (y - lo) / (hi - lo)
        out.append(f"<line x1='{left}' x2='{w - right}' y1='{py:.1f}' y2='{py:.1f}' class='g'/>"
                   f"<text x='{left - 6}' y='{py + 4:.1f}' class='ax' text-anchor='end'>{y:.2f}</text>")
    for j, (name, vals) in enumerate(series.items()):
        for i, v in enumerate(vals):
            if v is None:
                continue
            bh = max((base - top) * (v - lo) / (hi - lo), 1.5)
            x = left + i * slot + slot * 0.11 + j * bw
            out.append(f"<g class='vb' style='--d:{(i * k + j) * 35}ms'><rect x='{x:.1f}' y='{base - bh:.1f}' "
                       f"width='{bw - 2:.1f}' height='{bh:.1f}' rx='3' fill='{colors[name]}'>"
                       f"<title>{html.escape(cats[i])} · {name}: {v:.3f}</title></rect>"
                       f"<text x='{x + bw / 2 - 1:.1f}' y='{base - bh - 5:.1f}' class='vl' text-anchor='middle'>"
                       f"{v:.{digits}f}</text></g>")
    for i, c in enumerate(cats):
        x = left + i * slot + slot / 2
        out.append(f"<text x='{x:.1f}' y='{base + 16}' class='ax' text-anchor='end' "
                   f"transform='rotate(-30 {x:.1f} {base + 16})'>{html.escape(c)}</text>")
    keys = "".join(f"<span><i style='background:{colors[nm]}'></i>{nm}</span>" for nm in (legend or series))
    return f"<div class='ch-legend'>{keys}</div><svg viewBox='0 0 {w} {h}' class='ch-svg'>{''.join(out)}</svg>"


# -------------------------------------------------------------------- scatter ----
def scatter(points, xlab, ylab, w=900, h=420):
    """points: dicts with x, y, label, kind in {'final', 'front', 'dominated'}."""
    left, right, top, base = 56, 24, 20, h - 46
    xs, ys = [p["x"] for p in points], [p["y"] for p in points]
    x0, x1 = min(xs), max(xs)
    pad = (x1 - x0) * 0.08 or 1
    x0, x1 = x0 - pad, x1 + pad
    y0, y1 = np.floor(min(ys) * 20) / 20 - 0.02, min(np.ceil(max(ys) * 20) / 20 + 0.02, 1.0)
    X = lambda v: left + (w - left - right) * (v - x0) / (x1 - x0)
    Y = lambda v: base - (base - top) * (v - y0) / (y1 - y0)
    out = []
    for y in np.linspace(y0, y1, 6):
        out.append(f"<line x1='{left}' x2='{w - right}' y1='{Y(y):.1f}' y2='{Y(y):.1f}' class='g'/>"
                   f"<text x='{left - 8}' y='{Y(y) + 4:.1f}' class='ax' text-anchor='end'>{y:.2f}</text>")
    for x in np.linspace(x0, x1, 7):
        out.append(f"<text x='{X(x):.1f}' y='{base + 18}' class='ax' text-anchor='middle'>{x:.0f}</text>")
    out.append(f"<text x='{(left + w - right) / 2}' y='{h - 6}' class='ax t' text-anchor='middle'>{xlab}</text>"
               f"<text x='14' y='{(top + base) / 2}' class='ax t' text-anchor='middle' "
               f"transform='rotate(-90 14 {(top + base) / 2})'>{ylab}</text>")
    front = sorted([p for p in points if p["kind"] in ("front", "final")], key=lambda p: p["x"])
    if len(front) > 1:
        pts = " ".join(f"{X(p['x']):.1f},{Y(p['y']):.1f}" for p in front)
        out.append(f"<polyline points='{pts}' class='sc-front' pathLength='1'/>")
    order = {id(p): k for k, p in enumerate(sorted(points, key=lambda p: p["x"]))}
    for i, p in enumerate(sorted(points, key=lambda p: p["kind"] == "final")):
        dy = -14 if order[id(p)] % 2 else 20
        fill = {"final": YELLOW, "front": NAVY, "dominated": GREY}[p["kind"]]
        r = 11 if p["kind"] == "final" else 8
        lx = X(p["x"])
        anchor = "middle"
        out.append(f"<g class='sc-pt {p['kind']}' style='--d:{i * 90}ms'>"
                   f"<circle cx='{X(p['x']):.1f}' cy='{Y(p['y']):.1f}' r='{r}' fill='{fill}'>"
                   f"<title>{html.escape(p['label'])}: {p['x']:.2f}, F1 {p['y']:.3f}</title></circle>"
                   f"<text x='{lx:.1f}' y='{Y(p['y']) + dy:.1f}' text-anchor='{anchor}' class='sc-lab'>"
                   f"{html.escape(p['label'])}</text></g>")
    keys = (f"<span><i style='background:{YELLOW};border:2px solid {NAVY}'></i>final model</span>"
            f"<span><i style='background:{NAVY}'></i>Pareto front (nothing beats it on both)</span>"
            f"<span><i style='background:{GREY}'></i>dominated</span>")
    return f"<div class='ch-legend'>{keys}</div><svg viewBox='0 0 {w} {h}' class='ch-svg'>{''.join(out)}</svg>"


# ----------------------------------------------------------------- KPI cards ----
def kpi(value, label, sub="", tone="navy", frac=None, target=None, delay=0):
    """frac: 0..1 bar fill; target: 0..1 marker on the bar."""
    bar = ""
    if frac is not None:
        mark = f"<div class='kp-target' style='left:{100 * target:.1f}%'></div>" if target is not None else ""
        bar = f"<div class='kp-track'><div class='kp-fill' style='width:{100 * min(frac, 1):.1f}%'></div>{mark}</div>"
    return (f"<div class='kp {tone}' style='--d:{delay}ms'><div class='kp-v'>{value}</div>"
            f"<div class='kp-l'>{label}</div>{bar}<div class='kp-s'>{sub}</div></div>")


def before_after(before, after, label, target=None, delay=0):
    good = target is not None and after <= target
    t = f" · target ≤ {target:.2f}" if target is not None else ""
    return (f"<div class='ba {'met' if good else 'missed' if target is not None else ''}' style='--d:{delay}ms'>"
            f"<div class='ba-l'>{label}</div><div class='ba-row'><span class='ba-b'>{before:.3f}</span>"
            f"<span class='ba-arrow'>→</span><span class='ba-a'>{after:.3f}</span></div>"
            f"<div class='ba-track'><div class='ba-fill b' style='width:{min(before, 1) * 100 / 0.4:.1f}%'></div>"
            f"<div class='ba-fill a' style='width:{min(after, 1) * 100 / 0.4:.1f}%'></div>"
            + (f"<div class='kp-target' style='left:{target * 100 / 0.4:.1f}%'></div>" if target else "")
            + f"</div><div class='kp-s'>{'✓ met' if good else ('✗ missed' if target is not None else '')}{t}</div></div>")


# --------------------------------------------------------------- reliability ----
def reliability(p, y, temperature, bins=10, w=520, h=440):
    """Animated reliability diagram from calibrated p(false) and labels (before = undo the temperature)."""
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    raw = 1 / (1 + np.exp(-np.log(p / (1 - p)) * temperature))
    left, top, size = 54, 18, min(w - 70, h - 70)
    X = lambda v: left + size * (v - 0.5) / 0.5
    Y = lambda v: top + size * (1 - v)
    out = [f"<rect x='{left}' y='{top}' width='{size}' height='{size}' class='rl-bg'/>"]
    for v in np.linspace(0.5, 1, 6):
        out.append(f"<text x='{X(v):.1f}' y='{top + size + 16}' class='ax' text-anchor='middle'>{v:.1f}</text>")
    for v in np.linspace(0, 1, 6):
        out.append(f"<line x1='{left}' x2='{left + size}' y1='{Y(v):.1f}' y2='{Y(v):.1f}' class='g'/>"
                   f"<text x='{left - 6}' y='{Y(v) + 4:.1f}' class='ax' text-anchor='end'>{v:.1f}</text>")
    out.append(f"<line x1='{X(0.5)}' y1='{Y(0.5)}' x2='{X(1)}' y2='{Y(1)}' class='rl-perfect'/>")
    for name, q, cls in (("before", raw, "b"), ("after", p, "a")):
        conf = np.maximum(q, 1 - q)
        right = (q >= 0.5) == (np.asarray(y) == 1)
        edges = np.linspace(0.5, 1, bins + 1)
        pts = []
        for lo_, hi_ in zip(edges[:-1], edges[1:]):
            m = (conf >= lo_) & (conf < hi_ if hi_ < 1 else conf <= hi_)
            if m.sum() >= 10:
                pts.append((conf[m].mean(), right[m].mean(), m.sum()))
        line = " ".join(f"{X(c):.1f},{Y(a):.1f}" for c, a, _ in pts)
        out.append(f"<polyline points='{line}' class='rl-line {cls}' pathLength='1'/>")
        for i, (c, a, n) in enumerate(pts):
            out.append(f"<circle cx='{X(c):.1f}' cy='{Y(a):.1f}' r='5' class='rl-pt {cls}' style='--d:{600 + i * 60}ms'>"
                       f"<title>{name}: confidence {c:.2f}, accuracy {a:.2f}, {n} sentences</title></circle>")
    out.append(f"<text x='{left + size / 2}' y='{h - 4}' class='ax t' text-anchor='middle'>confidence</text>"
               f"<text x='14' y='{top + size / 2}' class='ax t' text-anchor='middle' "
               f"transform='rotate(-90 14 {top + size / 2})'>accuracy</text>")
    keys = (f"<span><i style='background:{GREY}'></i>before (T = 1)</span>"
            f"<span><i style='background:{LIME_DARK}'></i>after (T = {temperature:.2f})</span>"
            f"<span><i class='dash'></i>perfect</span>")
    return f"<div class='ch-legend'>{keys}</div><svg viewBox='0 0 {w} {h}' class='ch-svg rl'>{''.join(out)}</svg>"


# ---------------------------------------------------------------- line chart ----
def lines(series, points=(), xlab="", ylab="", x0=0.0, x1=1.0, y0=0.0, y1=1.0, w=900, h=380, ticks=5):
    """series: (name, xs, ys, color) drawn as animated lines. points: (name, x, y, color, label) dots."""
    left, top, pw, ph = 56, 16, w - 76, h - 60
    X = lambda v: left + pw * (v - x0) / (x1 - x0)
    Y = lambda v: top + ph * (1 - (v - y0) / (y1 - y0))
    out = [f"<rect x='{left}' y='{top}' width='{pw}' height='{ph}' class='ln-bg'/>"]
    for i in range(ticks + 1):
        xv, yv = x0 + (x1 - x0) * i / ticks, y0 + (y1 - y0) * i / ticks
        out.append(f"<line x1='{left}' x2='{left + pw}' y1='{Y(yv):.1f}' y2='{Y(yv):.1f}' class='g'/>"
                   f"<text x='{left - 6}' y='{Y(yv) + 4:.1f}' class='ax' text-anchor='end'>{yv:.2f}</text>"
                   f"<text x='{X(xv):.1f}' y='{top + ph + 16}' class='ax' text-anchor='middle'>{xv:.0%}</text>")
    for i, (name, xs, ys, color) in enumerate(series):
        pts = " ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in zip(xs, ys))
        out.append(f"<polyline points='{pts}' class='ln-line' pathLength='1' "
                   f"style='stroke:{color};animation-delay:{i * 0.4:.1f}s'><title>{html.escape(name)}</title></polyline>")
    for i, (name, x, y, color, label) in enumerate(points):
        out.append(f"<g class='ln-pt' style='--d:{1200 + i * 200}ms'><circle cx='{X(x):.1f}' cy='{Y(y):.1f}' r='7' "
                   f"style='fill:{color}'><title>{html.escape(name)}: {label}</title></circle>"
                   f"<text x='{X(x) - 10:.1f}' y='{Y(y) - 12:.1f}' class='ax ln-lab' text-anchor='end'>"
                   f"{html.escape(label)}</text></g>")
    out.append(f"<text x='{left + pw / 2}' y='{h - 6}' class='ax t' text-anchor='middle'>{html.escape(xlab)}</text>"
               f"<text x='14' y='{top + ph / 2}' class='ax t' text-anchor='middle' "
               f"transform='rotate(-90 14 {top + ph / 2})'>{html.escape(ylab)}</text>")
    keys = "".join(f"<span><i style='background:{c}'></i>{html.escape(n)}</span>" for n, _, _, c in series)
    if points:
        keys += "<span><i style='background:#fff;border:2px solid #104A55'></i>the app's thresholds</span>"
    return f"<div class='ch-legend'>{keys}</div><svg viewBox='0 0 {w} {h}' class='ch-svg ln'>{''.join(out)}</svg>"


# ------------------------------------------------------------- failure cards ----
CATEGORY = {"shift_word_prior": ("Word-prior shortcut", "🎲"), "word_found_sentence_missed": ("Heads disagree", "🔀"),
            "typo_hides_lie": ("Typo hides the lie", "⌨️"), "wrong_photo": ("Wrong photo not noticed", "🖼️"),
            "false_alarm": ("False alarm", "🚨"), "confident_miss": ("Confident miss", "🙈")}


def crop_photo(path, size=420):
    """Left panel (photo + heat map) of a failure figure, as a data URI."""
    if not Path(path).exists():
        return ""
    im = Image.open(path).convert("RGB")
    im = im.crop((0, 0, int(im.width * 0.5), im.height))
    ink = np.asarray(ImageChops.difference(im, Image.new("RGB", im.size, (255, 255, 255))).convert("L")) > 12
    cols, rows = np.where(ink.mean(0) > 0.6)[0], np.where(ink.mean(1) > 0.3)[0]
    if len(cols) and len(rows):
        im = im.crop((cols.min(), rows.min(), cols.max() + 1, rows.max() + 1))
    im.thumbnail((size, size))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def failure_cards(df, fig_dir):
    out = []
    for i, r in enumerate(df.itertuples()):
        name, icon = CATEGORY.get(r.category, (r.category.replace("_", " "), "•"))
        words = r.caption.split()
        fi = int(r.flagged_index)
        shown = " ".join(f"<mark>{html.escape(w)}</mark>" if j == fi else html.escape(w) for j, w in enumerate(words))
        lie = int(r.label) == 1
        truth = f"lie · “{html.escape(r.wrong_word)}” planted" if lie else "true sentence"
        p = float(r.p_false)
        img = crop_photo(Path(fig_dir) / f"failure_{r.case}.png")
        out.append(
            f"<div class='fc' style='--d:{i * 90}ms'>"
            f"<div class='fc-img'>{f'<img src={chr(39)}{img}{chr(39)}>' if img else ''}"
            f"<span class='fc-case'>{r.case}</span><span class='fc-split'>{r.split}</span></div>"
            f"<div class='fc-body'><div class='fc-badge'>{icon} {name}</div>"
            f"<div class='fc-cap'>“{shown}”</div>"
            f"<div class='fc-vs'><div><span>truth</span><b class='{'lie' if lie else 'ok'}'>{truth}</b></div>"
            f"<div><span>model</span><b>{html.escape(r.answer)}</b></div></div>"
            f"<div class='fc-meter'><div class='fc-meter-fill' style='width:{100 * p:.1f}%'></div>"
            f"<em>p(false) {p:.3f}</em></div>"
            f"<details><summary>Why, and how to fix it</summary>"
            f"<p><b>Cause.</b> {html.escape(r.suggested_cause)}</p><p><b>Fix.</b> {html.escape(r.suggested_fix)}</p>"
            f"</details></div></div>")
    return "<div class='fc-grid'>" + "".join(out) + "</div>"


# ---------------------------------------------------------------- model card ----
ICONS = {"intended use": "🎯", "model": "🧠", "data": "🗂️", "results": "📊", "limitations": "⚠️",
         "ethical risks": "🛡️", "sources and licences": "⚖️"}


def model_card_html(text, badges):
    title_m = re.search(r"^##\s+(.+)$", text, re.M)
    title = title_m.group(1) if title_m else "Model card"
    note_m = re.search(r"^\*(.+)\*$", text, re.M)
    sections = re.split(r"^###\s+", text, flags=re.M)[1:]
    cards = []
    for i, sec in enumerate(sections):
        head, _, body = sec.partition("\n")
        key = head.strip().lower()
        wide = " wide" if key in ("results", "limitations", "intended use") else ""
        cards.append(f"<section class='mc{wide}' style='--d:{i * 110}ms'><h3><span>{ICONS.get(key, '•')}</span>"
                     f"{html.escape(head.strip())}</h3><div class='mc-body'>{MD.render(body)}</div></section>")
    badge_html = "".join(f"<span class='mc-badge {tone}'><b>{v}</b>{l}</span>" for v, l, tone in badges)
    note = f"<div class='mc-note'>{html.escape(note_m.group(1))}</div>" if note_m else ""
    return (f"<div class='mc-hero'><div class='mc-kicker'>MODEL CARD</div><h2>{html.escape(title)}</h2>"
            f"<div class='mc-badges'>{badge_html}</div>{note}</div><div class='mc-grid'>{''.join(cards)}</div>")


# ----------------------------------------------------------------------- CSS ----
CSS = f"""
@keyframes ch-grow {{ from {{ transform: scaleX(0); }} to {{ transform: scaleX(1); }} }}
@keyframes ch-rise {{ from {{ transform: scaleY(0); }} to {{ transform: scaleY(1); }} }}
@keyframes ch-pop {{ 0% {{ transform: scale(0); opacity:0; }} 70% {{ transform: scale(1.25); }} 100% {{ transform: scale(1); opacity:1; }} }}
@keyframes ch-up {{ from {{ opacity:0; transform: translateY(14px); }} to {{ opacity:1; transform:none; }} }}
@keyframes ch-draw {{ from {{ stroke-dashoffset: 1; }} to {{ stroke-dashoffset: 0; }} }}
@keyframes ch-fade {{ from {{ opacity: 0; }} to {{ opacity: 1; }} }}
.ch-card {{ background:{WHITE}; border-radius: 12px; padding: 18px 20px; animation: ch-up .45s ease both; }}
.ch-title {{ font-family: Oswald, Impact, sans-serif; font-size: 1.25rem; letter-spacing:.05em; text-transform: uppercase;
  color:{NAVY}; margin-bottom: 10px; }}
.ch-note {{ font-size: .82rem; color:{SOFT}; margin-top: 10px; }}
.ch-svg {{ width: 100%; height: auto; display:block; }}
.ch-svg .g {{ stroke:{LINE}; }}
.ch-svg .ax {{ font-size: 12px; fill:{NAVY}; font-family: Inter, sans-serif; }}
.ch-svg .ax.t {{ font-weight: 600; }}
.ch-legend {{ display:flex; gap: 16px; flex-wrap: wrap; font-size:.85rem; color:{NAVY}; margin-bottom: 6px; }}
.ch-legend i {{ display:inline-block; width: 12px; height: 12px; border-radius: 50%; margin-right: 6px; vertical-align:-1px; }}
.ch-legend i.dash {{ border-radius: 0; height: 0; border-top: 2px dashed {NAVY}; width: 16px; }}
/* hbars */
.hb {{ display:flex; flex-direction:column; gap: 8px; }}
.hb-row {{ display:grid; grid-template-columns: 210px 1fr 110px; gap: 12px; align-items:center; color:{NAVY};
  animation: ch-up .4s ease both; animation-delay: var(--d); }}
.hb-lab {{ font-size: .95rem; }}
.hb-track {{ position:relative; background:{MIST}; border-radius: 6px; height: 26px; }}
.hb-bar {{ height:100%; border-radius: 6px; background:{NAVY}; transform-origin:left; animation: ch-grow .9s cubic-bezier(.2,.8,.2,1) both;
  animation-delay: var(--d); }}
.hb-row.hi .hb-bar {{ background:{YELLOW}; box-shadow: inset 0 0 0 2px {NAVY}; }}
.hb-row.hi .hb-lab {{ font-weight: 700; }}
.hb-err {{ position:absolute; top: 50%; height: 2px; background:{NAVY}; opacity:.7; animation: ch-fade .4s ease both;
  animation-delay: calc(var(--d) + .8s); }}
.hb-val {{ font-family: Oswald, Impact, sans-serif; font-size: 1.15rem; color:{NAVY}; }}
.hb-val small {{ font-family: Inter, sans-serif; font-size: .72rem; opacity: .7; }}
/* vbars */
.vb rect {{ transform-box: fill-box; transform-origin: bottom; animation: ch-rise .8s cubic-bezier(.2,.8,.2,1) both;
  animation-delay: var(--d); }}
.vb .vl {{ font-size: 10.5px; fill:{NAVY}; animation: ch-fade .3s ease both; animation-delay: calc(var(--d) + .7s); }}
.vb rect:hover {{ opacity: .8; }}
/* scatter */
.sc-pt circle {{ transform-box: fill-box; transform-origin: center; animation: ch-pop .55s ease both; animation-delay: var(--d);
  stroke:{WHITE}; stroke-width: 2; cursor: pointer; }}
.sc-pt.final circle {{ stroke:{NAVY}; stroke-width: 3; }}
.sc-pt circle:hover {{ r: 13; }}
.sc-lab {{ font-size: 11.5px; fill:{NAVY}; animation: ch-fade .4s ease both; animation-delay: calc(var(--d) + .4s); }}
.sc-pt.dominated .sc-lab {{ fill:{GREY}; }}
.sc-pt.final .sc-lab {{ font-weight: 700; }}
.sc-front {{ fill:none; stroke:{NAVY}; stroke-width: 2; stroke-dasharray: 1; stroke-dashoffset: 1; opacity:.35;
  animation: ch-draw 1.2s ease .4s forwards; }}
/* kpi */
.kp-grid {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; }}
.kp {{ border-radius: 12px; padding: 16px 18px; animation: ch-up .5s ease both; animation-delay: var(--d); }}
.kp.navy {{ background:{NAVY}; }} .kp.navy * {{ color:{ICE} !important; }}
.kp.lime {{ background:{YELLOW}; }} .kp.lime * {{ color:{NAVY} !important; }}
.kp.white {{ background:{WHITE}; }} .kp.white * {{ color:{NAVY} !important; }}
.kp-v {{ font-family: Oswald, Impact, sans-serif; font-size: 2.4rem; line-height: 1.05; }}
.kp-l {{ font-weight: 600; margin-top: 2px; }}
.kp-s {{ font-size: .78rem; opacity: .8; margin-top: 6px; }}
.kp-track, .ba-track {{ position:relative; height: 8px; border-radius: 4px; background: rgba(127,127,127,.25); margin-top: 10px; }}
.kp-fill {{ height:100%; border-radius: 4px; background: currentColor; transform-origin:left;
  animation: ch-grow 1.1s cubic-bezier(.2,.8,.2,1) both; animation-delay: calc(var(--d) + .2s); }}
.kp.navy .kp-fill {{ background:{YELLOW}; }} .kp.lime .kp-fill, .kp.white .kp-fill {{ background:{NAVY}; }}
.kp-target {{ position:absolute; top: -4px; width: 2px; height: 16px; background: currentColor; }}
.kp.navy .kp-target {{ background:{ICE}; }} .kp.lime .kp-target {{ background:{NAVY}; }}
.ba {{ background:{WHITE}; border-radius: 12px; padding: 16px 18px; color:{NAVY}; animation: ch-up .5s ease both;
  animation-delay: var(--d); border-top: 6px solid {GREY}; }}
.ba.met {{ border-top-color:{NAVY}; }} .ba.missed {{ border-top-color:{YELLOW}; }}
.ba * {{ color:{NAVY} !important; }}
.ba-l {{ font-weight: 600; }}
.ba-row {{ font-family: Oswald, Impact, sans-serif; font-size: 2rem; display:flex; gap: 10px; align-items:baseline; }}
.ba-b {{ opacity: .45; font-size: 1.4rem; text-decoration: line-through; }}
.ba-arrow {{ font-size: 1.2rem; opacity:.6; }}
.ba-fill {{ position:absolute; left:0; top:0; height:100%; border-radius: 4px; transform-origin:left;
  animation: ch-grow 1s cubic-bezier(.2,.8,.2,1) both; }}
.ba-fill.b {{ background:{GREY}; opacity:.5; animation-delay: calc(var(--d) + .1s); }}
.ba-fill.a {{ background:{LIME_DARK}; animation-delay: calc(var(--d) + .6s); }}
.ba .kp-target {{ background:{NAVY}; }}
/* reliability */
.rl .rl-bg {{ fill:{ICE}; }}
.ln .ln-bg {{ fill:{ICE}; }}
.ln-line {{ fill:none; stroke-width: 3.5; stroke-linejoin: round; stroke-dasharray: 1; stroke-dashoffset: 1;
  animation: ch-draw 1.4s ease forwards; }}
.ln-pt {{ transform-box: fill-box; transform-origin:center; animation: ch-pop .45s ease both; animation-delay: var(--d); }}
.ln-pt circle {{ stroke:{NAVY}; stroke-width: 2; }}
.ln-lab {{ font-weight: 600; }}
.rl-perfect {{ stroke:{NAVY}; stroke-dasharray: 5 4; stroke-width: 1.5; }}
.rl-line {{ fill:none; stroke-width: 3.5; stroke-dasharray: 1; stroke-dashoffset: 1; animation: ch-draw 1.4s ease forwards; }}
.rl-line.b {{ stroke:{GREY}; }} .rl-line.a {{ stroke:{LIME_DARK}; animation-delay: .5s; }}
.rl-pt {{ transform-box: fill-box; transform-origin:center; animation: ch-pop .4s ease both; animation-delay: var(--d);
  stroke:{WHITE}; stroke-width: 2; }}
.rl-pt.b {{ fill:{GREY}; }} .rl-pt.a {{ fill:{LIME_DARK}; }}
/* zone bar (light) */
.zl {{ position:relative; display:flex; height: 44px; border-radius: 8px; overflow:hidden; margin: 22px 0 4px;
  font-family: Oswald, Impact, sans-serif; letter-spacing:.08em; font-size:.85rem; }}
.zl > div {{ display:flex; align-items:center; justify-content:center; transform-origin:left;
  animation: ch-grow .8s ease both; }}
.zl .ok {{ background:{NAVY}; color:{ICE} !important; }}
.zl .ns {{ background:{GREY}; color:{WHITE} !important; animation-delay:.25s; }}
.zl .warn {{ background:{YELLOW}; color:{NAVY} !important; animation-delay:.5s; }}
.zl-axis {{ display:flex; justify-content:space-between; font-size:.78rem; color:{NAVY}; }}
.zl-marks {{ position:relative; height: 18px; font-size:.78rem; color:{NAVY}; }}
.zl-marks span {{ position:absolute; transform: translateX(-50%); }}
/* failure cards */
.fc-intro {{ color:{WHITE}; margin: 4px 2px 12px; font-size: .95rem; }}
.fc-grid {{ display:grid; grid-template-columns: repeat(auto-fill, minmax(340px, 1fr)); gap: 14px; }}
.fc {{ background:{WHITE}; border-radius: 14px; overflow:hidden; color:{NAVY}; animation: ch-up .5s ease both;
  animation-delay: var(--d); transition: transform .2s, box-shadow .2s; }}
.fc:hover {{ transform: translateY(-4px); box-shadow: 0 10px 24px rgba(0,0,0,.25); }}
.fc * {{ color:{NAVY}; }}
.fc-img {{ position:relative; background:{NAVY}; aspect-ratio: 1.6; overflow:hidden; }}
.fc-img img {{ width:100%; height:100%; object-fit: cover; transition: transform .4s; }}
.fc:hover .fc-img img {{ transform: scale(1.05); }}
.fc-case {{ position:absolute; left: 12px; top: 10px; background:{YELLOW}; font-family: Oswald, Impact, sans-serif;
  font-size: 1.4rem; width: 38px; height: 38px; border-radius: 50%; display:flex; align-items:center; justify-content:center; }}
.fc-split {{ position:absolute; right: 12px; top: 12px; background:{NAVY}; color:{ICE} !important; font-size:.72rem;
  padding: 2px 8px; border-radius: 10px; text-transform: uppercase; letter-spacing:.08em; }}
.fc-body {{ padding: 14px 16px 16px; }}
.fc-badge {{ display:inline-block; background:{MIST}; padding: 3px 10px; border-radius: 12px; font-size:.8rem; font-weight:600; }}
.fc-cap {{ font-size: 1.1rem; margin: 10px 0; line-height: 1.4; }}
.fc-cap mark {{ background:{YELLOW}; padding: 0 4px; border-radius: 3px; }}
.fc-vs {{ display:grid; grid-template-columns: 1fr 1fr; gap: 8px; }}
.fc-vs > div {{ background:{ICE}; border-radius: 8px; padding: 6px 10px; }}
.fc-vs span {{ display:block; font-size:.7rem; text-transform: uppercase; letter-spacing:.1em; opacity:.65; }}
.fc-vs b.lie {{ background:{YELLOW}; padding: 0 4px; border-radius: 3px; }}
.fc-meter {{ position:relative; height: 22px; background:{MIST}; border-radius: 11px; margin: 10px 0; overflow:hidden; }}
.fc-meter-fill {{ height:100%; background: linear-gradient(90deg, {NAVY}, {LIME_DARK}); transform-origin:left;
  animation: ch-grow 1s ease both; animation-delay: calc(var(--d) + .3s); }}
.fc-meter em {{ position:absolute; right: 10px; top: 2px; font-style: normal; font-size:.78rem; font-weight: 600; }}
.fc details summary {{ cursor:pointer; font-weight: 600; font-size: .9rem; }}
.fc details p {{ font-size: .88rem; margin: 6px 0; }}
/* model card */
.mc-hero {{ background:{NAVY}; border-radius: 14px; padding: 26px 30px; animation: ch-up .5s ease both;
  background-image: radial-gradient(circle at 92% 0%, {SOFT} 0, transparent 55%); }}
.mc-hero * {{ color:{ICE} !important; }}
.mc-kicker {{ font-family: Oswald, Impact, sans-serif; letter-spacing:.2em; font-size:.8rem; color:{YELLOW} !important; }}
.mc-hero h2 {{ font-family: Oswald, Impact, sans-serif !important; font-size: 2.2rem !important; margin: 4px 0 14px !important;
  color:{YELLOW} !important; }}
.mc-badges {{ display:flex; flex-wrap: wrap; gap: 8px; }}
.mc-badge {{ display:inline-flex; gap: 6px; align-items: baseline; padding: 6px 12px; border-radius: 20px;
  background: rgba(255,255,255,.1); font-size:.85rem; animation: ch-pop .5s ease both; }}
.mc-badge b {{ font-family: Oswald, Impact, sans-serif; font-size: 1.15rem; }}
.mc-badge.lime {{ background:{YELLOW}; }} .mc-hero .mc-badge.lime, .mc-hero .mc-badge.lime * {{ color:{NAVY} !important; }}
.mc-note {{ margin-top: 12px; font-size: .82rem; opacity: .75; font-style: italic; }}
.mc-grid {{ display:grid; grid-template-columns: repeat(2, 1fr); gap: 14px; margin-top: 14px; }}
.mc {{ background:{WHITE}; border-radius: 14px; padding: 18px 22px; color:{NAVY}; animation: ch-up .5s ease both;
  animation-delay: var(--d); border-top: 5px solid {NAVY}; }}
.mc.wide {{ grid-column: span 2; }}
.mc:nth-child(5) {{ border-top-color:{YELLOW}; }}
.mc * {{ color:{NAVY}; }}
.mc h3 {{ font-family: Oswald, Impact, sans-serif !important; text-transform: uppercase; letter-spacing:.06em;
  font-size: 1.3rem !important; margin: 0 0 8px !important; display:flex; align-items:center; gap: 10px; }}
.mc h3 span {{ display:inline-flex; width: 36px; height: 36px; border-radius: 50%; background:{MIST}; align-items:center;
  justify-content:center; font-size: 1.1rem; }}
.mc-body ul {{ padding-left: 0; list-style: none; margin: 0; }}
.mc-body li {{ padding: 8px 0 8px 18px; border-bottom: 1px solid {MIST}; position:relative; line-height: 1.5; }}
.mc-body li:last-child {{ border-bottom: none; }}
.mc-body li::before {{ content:''; position:absolute; left: 2px; top: 16px; width: 7px; height: 7px; border-radius: 50%;
  background:{LIME_DARK}; }}
.mc-body strong {{ background: linear-gradient(transparent 60%, {YELLOW} 60%); }}
.mc-body table, .mc-body th, .mc-body td {{ border-left: none !important; border-right: none !important; border-top: none !important; }}
.mc-body table {{ border: none !important; width: 100%; border-collapse: separate; border-spacing: 0; margin: 6px 0 10px; font-size: .95rem; }}
.mc-body th {{ background:{NAVY}; color:{ICE} !important; padding: 9px 12px; text-align:left; font-weight:600; }}
.mc-body th:first-child {{ border-radius: 8px 0 0 0; }} .mc-body th:last-child {{ border-radius: 0 8px 0 0; }}
.mc-body td {{ padding: 9px 12px; border-bottom: 1px solid {MIST}; }}
.mc-body td:not(:first-child) {{ font-family: Oswald, Impact, sans-serif; font-size: 1.1rem; }}
.mc-body tr:nth-child(even) td {{ background:{ICE}; }}
.mc-body code {{ background:{MIST}; padding: 1px 5px; border-radius: 4px; }}
@media (max-width: 800px) {{ .mc-grid {{ grid-template-columns: 1fr; }} .mc.wide {{ grid-column: auto; }}
  .hb-row {{ grid-template-columns: 120px 1fr 70px; }} }}
"""
