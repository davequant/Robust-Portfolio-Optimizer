"""Generator for the PortOpt README banner (docs/images/portopt-banner.png).

Writes ``banner_<option>.html`` next to this script: an inline-SVG drawing on the left plus the
wordmark on the right, in the same layout and fonts (Inter, JetBrains Mono) as the VolFore,
PairTrade and CurveCast banners. Options (all climbing account-growth lines; the README uses a):

  a  one bold gradient line with ring markers over three quieter lines
  b  four lines in the palette, each ending on a ring marker
  c  a fan of thin candidate lines with the chosen one drawn bold

Render at 2x with Playwright, for example (Node)::

    python docs/brand/make_banner.py a
    node -e "const {chromium}=require('playwright');(async()=>{const b=await chromium.launch();\
const p=await b.newPage({viewport:{width:1600,height:480},deviceScaleFactor:2});\
await p.goto('file://'+require('path').resolve('docs/brand/banner_a.html'));await p.waitForTimeout(500);\
await p.screenshot({path:'docs/images/portopt-banner.png'});await b.close()})()"
"""
import math
import random
import sys
from pathlib import Path

W, H = 1600, 480
X0, X1, YB, YT = 130, 650, 380, 100
A, B, BG, GRID = "#7aa2ff", "#4ade80", "#0b1220", "#2a3550"


def poly(pts, stroke, w=4.5, extra=""):
    p = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    return f'<polyline points="{p}" fill="none" stroke="{stroke}" stroke-width="{w}" stroke-linecap="round" stroke-linejoin="round" {extra}/>'


def dot(x, y, c, r=6.5):
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{BG}" stroke="{c}" stroke-width="3"/>'


GRAD = (f'<defs><linearGradient id="g" x1="0" x2="1"><stop offset="0" stop-color="{A}"/>'
        f'<stop offset="1" stop-color="{B}"/></linearGradient></defs>')


def walk(seed, drift, vol, n=13):
    rnd = random.Random(seed)
    v, out = 0.0, [0.0]
    for _ in range(n - 1):
        v = max(0.0, v + drift + vol * (rnd.random() - 0.45))
        out.append(v)
    return out


def smooth(pts):  # Catmull-Rom through the points, as one SVG path
    d = f"M{pts[0][0]:.1f} {pts[0][1]:.1f}"
    for i in range(len(pts) - 1):
        p0, p1, p2 = pts[max(i - 1, 0)], pts[i], pts[i + 1]
        p3 = pts[min(i + 2, len(pts) - 1)]
        c1 = (p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6)
        c2 = (p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6)
        d += f" C{c1[0]:.1f} {c1[1]:.1f} {c2[0]:.1f} {c2[1]:.1f} {p2[0]:.1f} {p2[1]:.1f}"
    return d


def path(d, stroke, w=4.5, extra=""):
    return f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="{w}" stroke-linecap="round" {extra}/>'


def lines(specs, n=13, x0=X0, x1=X1, top=YT, bot=YB):
    """specs: (seed, drift, vol). Returns point lists scaled to a shared box from a common start."""
    ws = [walk(*sp, n=n) for sp in specs]
    hi = max(max(w) for w in ws)
    return [[(x0 + (x1 - x0) * i / (n - 1), bot - (bot - top) * v / hi) for i, v in enumerate(w)] for w in ws]


def axis_years():
    return [f'<line x1="{X0}" y1="{YB + 18}" x2="{X1}" y2="{YB + 18}" stroke="{GRID}" stroke-width="1.5"/>',
            f'<text x="{X0}" y="{YB + 46}" fill="#61708f" font-size="15" font-family="JetBrains Mono">2003</text>',
            f'<text x="{X1}" y="{YB + 46}" fill="#61708f" font-size="15" text-anchor="end" font-family="JetBrains Mono">2026</text>']


SPECS = [(11, 1.0, 2.6), (5, 0.8, 2.4), (8, 0.62, 2.0), (3, 0.45, 1.6)]


def option_a():
    """One highlighted climbing line with ring markers, three quieter lines behind it."""
    pts = lines(SPECS)
    svg = axis_years()
    for p in pts[1:]:
        svg.append(path(smooth(p), "#4a6496", 2.2, 'opacity=".75"'))
    svg.append(path(smooth(pts[0]), "url(#g)", 5))
    svg += [dot(*pts[0][i], A if i < 6 else B) for i in (0, 2, 4, 6, 8, 10, 12)]
    return svg


def option_b():
    """Four climbing lines in the palette, each ending on a ring marker, faint guides back to the start."""
    pts = lines(SPECS)
    cols = [B, "#53c6c2", "#5fb4ef", A]
    svg = axis_years()
    for p, c in zip(pts[::-1], cols[::-1]):
        svg.append(path(smooth(p), c, 3.6, 'opacity=".95"'))
    for p, c in zip(pts, cols):
        x, y = p[-1]
        svg.append(f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{x:.1f}" y2="{YB + 18}" stroke="#4a5a80" stroke-width="1.4" stroke-dasharray="3 5"/>')
        svg.append(dot(x, y, c))
    svg.append(dot(*pts[0][0], A))
    return svg


def option_c():
    """A fan of many thin climbing lines (the candidates) with the chosen one drawn bold over them."""
    rnd = random.Random(21)
    many = [(rnd.randint(1, 999), 0.35 + 0.6 * rnd.random(), 1.4 + 1.2 * rnd.random()) for _ in range(14)]
    pts = lines([SPECS[0]] + many)
    svg = axis_years()
    for p in pts[1:]:
        svg.append(path(smooth(p), "#4a6496", 1.5, 'opacity=".5"'))
    svg.append(path(smooth(pts[0]), "url(#g)", 5))
    svg += [dot(*pts[0][i], A if i < 6 else B) for i in (0, 3, 6, 9, 12)]
    return svg


def html(svg) -> str:
    return f'''<!doctype html><html><head><meta charset="utf-8"><style>
html,body{{margin:0;background:{BG}}}
.wrap{{width:{W}px;height:{H}px;position:relative;overflow:hidden;background:radial-gradient(900px 420px at 26% 45%,#14254a 0%,{BG} 65%);font-family:"Inter Display","Inter",sans-serif}}
svg{{position:absolute;left:0;top:0}}
.word{{position:absolute;left:720px;top:150px;color:#e8eefc;font-size:136px;letter-spacing:-4px;line-height:1}}
.a{{font-weight:300;letter-spacing:-1px}} .b{{font-weight:700;background:linear-gradient(90deg,{A},{B});-webkit-background-clip:text;background-clip:text;color:transparent}}
.rule{{position:absolute;left:728px;top:298px;width:120px;height:3px;background:{A};border-radius:2px}}
.tag{{position:absolute;left:728px;top:318px;color:#8fa3c8;font:500 24px "JetBrains Mono",monospace}}
</style></head><body><div class="wrap"><svg width="{W}" height="{H}" viewBox="0 0 {W} {H}">{GRAD}
{"".join(svg)}</svg>
<div class="word"><span class="a">Port</span><span class="b">Opt</span></div><div class="rule"></div>
<div class="tag">Forecast-aware robust portfolio optimization</div></div></body></html>'''


if __name__ == "__main__":
    opts = {"a": option_a, "b": option_b, "c": option_c}
    for o in (sys.argv[1:] or list(opts)):
        Path(__file__).with_name(f"banner_{o}.html").write_text(html(opts[o]()))
