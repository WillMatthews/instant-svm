"""Generate the brutalist README figures in docs/.  Run: python docs/figures.py"""

from __future__ import annotations

import math
import random
from pathlib import Path

OUT = Path(__file__).parent

PAPER = "#F4F1EA"
INK = "#111111"
ACCENT = "#FF4F00"
MUTED = "#7A7670"
FONT = "'JetBrains Mono','IBM Plex Mono','SF Mono',Menlo,Consolas,'DejaVu Sans Mono',monospace"
SH = 6  # hard-shadow offset


def doc(w: int, h: int, body: str) -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
<defs>
  <style>
    text {{ font-family: {FONT}; fill: {INK}; }}
    .t {{ font-size: 15px; font-weight: 800; letter-spacing: 0.06em; }}
    .s {{ font-size: 12px; fill: {MUTED}; }}
    .m {{ font-size: 16px; font-weight: 700; }}
    .lbl {{ font-size: 13px; font-weight: 700; }}
    .chip {{ font-size: 12px; font-weight: 800; letter-spacing: 0.12em; fill: {PAPER}; }}
    .inv {{ fill: {PAPER}; }}
  </style>
  <marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
    <path d="M0,0 L10,5 L0,10 z" fill="{INK}"/>
  </marker>
  <pattern id="hatch" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
    <rect width="8" height="8" fill="{PAPER}"/>
    <line x1="0" y1="0" x2="0" y2="8" stroke="{ACCENT}" stroke-width="2.5"/>
  </pattern>
</defs>
<rect x="1.5" y="1.5" width="{w - 3}" height="{h - 3}" fill="{PAPER}" stroke="{INK}" stroke-width="3"/>
{body}
</svg>
"""


def box(x, y, w, h, title, sub="", fill=PAPER, dark=False):
    cls = "t inv" if dark else "t"
    out = [
        f'<rect x="{x + SH}" y="{y + SH}" width="{w}" height="{h}" fill="{INK}"/>',
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" stroke="{INK}" stroke-width="3"/>',
    ]
    cy = y + h / 2 + (-4 if sub else 5)
    out.append(f'<text x="{x + w / 2}" y="{cy}" text-anchor="middle" class="{cls}">{title}</text>')
    if sub:
        sc = ' style="fill:#2a2a2a"' if fill == ACCENT else ""
        scls = "s inv" if dark else "s"
        out.append(f'<text x="{x + w / 2}" y="{cy + 19}" text-anchor="middle" class="{scls}"{sc}>{sub}</text>')
    return "\n".join(out)


def chip(x, y, text, fill=INK):
    w = 14 + len(text) * 8.6
    return (
        f'<rect x="{x}" y="{y}" width="{w:.0f}" height="24" fill="{fill}"/>'
        f'<text x="{x + 7}" y="{y + 16.5}" class="chip">{text}</text>'
    )


def line(pts, arrow=True, dash=False, color=INK, width=3):
    d = " ".join(f"{'M' if i == 0 else 'L'}{x},{y}" for i, (x, y) in enumerate(pts))
    extra = ' marker-end="url(#a)"' if arrow else ""
    extra += ' stroke-dasharray="6 5"' if dash else ""
    return f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="miter"{extra}/>'


def label(x, y, text, cls="lbl", anchor="middle", extra=""):
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" class="{cls}"{extra}>{text}</text>'


def node(cx, cy, sym):
    return (
        f'<circle cx="{cx}" cy="{cy}" r="17" fill="{PAPER}" stroke="{INK}" stroke-width="3"/>'
        f'<text x="{cx}" y="{cy + 6}" text-anchor="middle" class="m" style="font-size:20px">{sym}</text>'
    )


# ── 1. pipeline ────────────────────────────────────────────────────────────────
def pipeline() -> str:
    b = []
    b.append(chip(30, 28, "01 / COMPILE — ONCE PER TASK — 7.6 ms GPU"))
    b.append(box(30, 72, 230, 70, "PROMPT", '"detect happy text"'))
    b.append(box(330, 72, 250, 70, "HYPERNET", "e5-base-v2 → (w, b)"))
    b.append(box(650, 72, 280, 70, "(w, b) ∈ ℝ⁷⁶⁹", "a standalone linear SVM", fill=ACCENT))
    b.append(line([(260 + SH, 107), (322, 107)]))
    b.append(line([(580 + SH, 107), (642, 107)]))

    b.append(f'<line x1="30" y1="188" x2="930" y2="188" stroke="{INK}" stroke-width="2" stroke-dasharray="2 6"/>')

    b.append(chip(30, 210, "02 / SCORE — NO LLM"))
    b.append(box(30, 254, 170, 70, "TEXT", "x"))
    b.append(box(260, 254, 230, 70, "FROZEN EMBED", "φ(x) ∈ S⁷⁶⁷"))
    b.append(box(550, 254, 230, 70, "w·φ(x) + b", "dot product · 2.5M/s", dark=False))
    b.append(box(840, 254, 90, 70, '<tspan style="font-size:22px">±1</tspan>', "", fill=INK, dark=True))
    b.append(line([(200 + SH, 289), (252, 289)]))
    b.append(line([(490 + SH, 289), (542, 289)]))
    b.append(line([(780 + SH, 289), (832, 289)]))
    b.append(line([(720, 142 + SH), (720, 246)]))
    return doc(960, 352, "\n".join(b))


# ── 2. hypernet internals ──────────────────────────────────────────────────────
def hypernet() -> str:
    b = []
    b.append(chip(30, 28, "HYPERNET — RESIDUAL DIRECTION + ANALYTIC BIAS"))

    b.append(box(30, 185, 120, 60, "PROMPT"))
    b.append(box(190, 175, 170, 80, "ENCODER", "e5-base-v2, fine-tuned"))
    b.append(line([(150 + SH, 215), (182, 215)]))

    # h fork
    b.append(line([(360 + SH, 215), (400, 215)], arrow=False))
    b.append(f'<rect x="395" y="210" width="10" height="10" fill="{INK}"/>')
    b.append(label(384, 205, "h", cls="m"))

    # upper: semantic direction
    b.append(line([(400, 215), (400, 120), (432, 120)]))
    b.append(box(440, 90, 160, 60, "h / ‖h‖", "unit prompt dir."))
    b.append(line([(600 + SH, 120), (632, 120)]))
    b.append(box(640, 95, 70, 50, "× s"))
    b.append(line([(710 + SH, 120), (751, 120)]))
    b.append(node(770, 120, "+"))

    # lower: learned shift
    b.append(line([(400, 215), (400, 310), (432, 310)]))
    b.append(box(440, 270, 270, 80, "LN → MLP", "768 → 384 → 769 · zero-init"))
    b.append(line([(710 + SH, 295), (770, 295), (770, 141)]))
    b.append(label(782, 225, "Δw", cls="m", anchor="start"))

    # outputs
    b.append(line([(787, 120), (842, 120)]))
    b.append(box(850, 90, 120, 60, "w", "∈ ℝ⁷⁶⁸", fill=ACCENT))

    b.append(line([(710 + SH, 330), (891, 330)]))
    b.append(label(760, 322, "b′", cls="m"))
    b.append(node(910, 330, "−"))
    b.append(line([(910, 150 + SH), (910, 311)]))
    b.append(label(922, 240, "w·μ", cls="m", anchor="start"))

    b.append(line([(910, 347), (910, 382)]))
    b.append(box(850, 390, 120, 60, "b", "∈ ℝ", fill=ACCENT))

    # annotations
    b.append(label(30, 412, "step 0: Δw = 0  ⇒  w = s·ĥ  (start on the prompt's own direction)", cls="s", anchor="start"))
    b.append(label(30, 436, "μ = E[φ(x)] over the training texts, ‖μ‖ = 0.84  (the e5 anisotropy cone)", cls="s", anchor="start"))
    return doc(1010, 480, "\n".join(b))


# ── 3. cone-centering geometry ─────────────────────────────────────────────────
def cone() -> str:
    rnd = random.Random(7)
    pw, ph = 450, 400
    axis = math.radians(52)
    wdir = axis + math.radians(38)  # normal of the separating hyperplane
    wx, wy = math.cos(wdir), math.sin(wdir)
    R = 235

    pts = []
    for _ in range(46):
        a = axis + rnd.gauss(0, 0.17)
        r = R + rnd.gauss(0, 14)
        pts.append((r * math.cos(a), r * math.sin(a)))
    mux = sum(p[0] for p in pts) / len(pts)
    muy = sum(p[1] for p in pts) / len(pts)

    def panel(ox_off: int, centered: bool) -> str:
        O = (ox_off + 70, 360)

        def P(x, y):  # math coords → svg
            return O[0] + x, O[1] - y

        s = []
        tag = "CENTRED — w·(x − μ) + b′ = 0" if centered else "UNCENTRED, b = 0 — w·x = 0"
        s.append(chip(ox_off + 24, 24, tag, fill=ACCENT if centered else INK))

        # hyperplane: points p with w·(p - c) = 0, c = μ (after) or origin (before)
        cx, cy = (mux, muy) if centered else (0.0, 0.0)
        tx, ty = -wy, wx
        L = 900
        (x1, y1), (x2, y2) = P(cx - L * tx, cy - L * ty), P(cx + L * tx, cy + L * ty)
        clip = f"clip{int(centered)}"
        s.append(
            f'<clipPath id="{clip}"><rect x="{ox_off + 12}" y="60" width="{pw - 24}" height="{ph - 72}"/></clipPath>'
        )
        # positive half-space, hatched
        far = 900
        hx, hy = P(cx - L * tx + far * wx, cy - L * ty + far * wy)
        hx2, hy2 = P(cx + L * tx + far * wx, cy + L * ty + far * wy)
        s.append(
            f'<g clip-path="url(#{clip})"><polygon points="{x1},{y1} {x2},{y2} {hx2},{hy2} {hx},{hy}" '
            f'fill="url(#hatch)" opacity="0.55"/>'
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{INK}" stroke-width="4"/></g>'
        )

        # unit-sphere arc
        a0, a1 = math.radians(18), math.radians(86)
        ax0, ay0 = P(R * math.cos(a0), R * math.sin(a0))
        ax1, ay1 = P(R * math.cos(a1), R * math.sin(a1))
        s.append(f'<path d="M{ax0},{ay0} A{R},{R} 0 0 0 {ax1},{ay1}" fill="none" stroke="{MUTED}" stroke-width="2" stroke-dasharray="3 5"/>')

        # embeddings: label = true side of the centred hyperplane
        for x, y in pts:
            pos = (x - mux) * wx + (y - muy) * wy > 0
            sx, sy = P(x, y)
            if pos:
                s.append(f'<rect x="{sx - 5}" y="{sy - 5}" width="10" height="10" fill="{ACCENT}" stroke="{INK}" stroke-width="1.5"/>')
            else:
                s.append(f'<circle cx="{sx}" cy="{sy}" r="5" fill="{INK}"/>')

        # mu vector
        mx, my = P(mux, muy)
        s.append(line([O, (mx - 8 * math.cos(axis), my + 8 * math.sin(axis))], width=2.5))
        s.append(f'<rect x="{O[0] - 5}" y="{O[1] - 5}" width="10" height="10" fill="{INK}"/>')
        s.append(label(O[0] - 10, O[1] + 26, "0", cls="m", anchor="start"))
        s.append(label(mx - 62, my + 40, "μ", cls="m", extra=' style="font-size:20px"'))

        verdict = "b′ is only the offset from μ" if centered else "all +1 (NaiveCos at t = 0)"
        s.append(label(ox_off + pw - 24, ph - 24, verdict, cls="lbl", anchor="end"))
        return "\n".join(s)

    body = panel(0, False) + "\n" + panel(pw, True)
    body += f'\n<line x1="{pw}" y1="0" x2="{pw}" y2="{ph}" stroke="{INK}" stroke-width="3"/>'
    return doc(pw * 2, ph, body)


if __name__ == "__main__":
    for name, fn in (("pipeline", pipeline), ("hypernet", hypernet), ("cone", cone)):
        (OUT / f"{name}.svg").write_text(fn())
        print("wrote", OUT / f"{name}.svg")
