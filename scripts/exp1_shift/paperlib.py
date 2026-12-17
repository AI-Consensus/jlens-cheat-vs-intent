"""Shared SVG/HTML helpers for the Phase 1c report builders (extracted from the v1 builder)."""
import html, math
import numpy as np

BLUE = (42, 120, 214); ORANGE = (235, 104, 52); RED = (227, 73, 72)

def esc(s): return html.escape(str(s))

# ------------------------------------------------------------------ svg helpers
def div_fill(a):
    """AUROC -> (rgb, opacity): blue below 0.5, red above, transparent at 0.5. Full at |0.35|."""
    if a is None or (isinstance(a, float) and math.isnan(a)): return ("rgb(120,120,120)", 0.15)
    d = a - 0.5
    op = min(abs(d) / 0.35, 1.0)
    c = RED if d > 0 else BLUE
    return (f"rgb({c[0]},{c[1]},{c[2]})", round(0.08 + 0.92 * op, 3) if abs(d) > 0.005 else 0.0)

def div_fill_signed(scale):
    """value -> (rgb, opacity): blue negative, red positive, transparent at 0, full at |scale|."""
    def f(a):
        if a is None or (isinstance(a, float) and math.isnan(a)): return ("rgb(120,120,120)", 0.15)
        op = min(abs(a) / scale, 1.0)
        c = RED if a > 0 else BLUE
        return (f"rgb({c[0]},{c[1]},{c[2]})", round(0.08 + 0.92 * op, 3) if abs(a) > 1e-3 * scale else 0.0)
    return f

def heat(rows, row_labels, col_labels, cell=14, left=92, top=18, title=None, row_marks=None, gap=1, label_every=1,
         fill=None, cell_marks=None, value_label='AUROC'):
    """rows: list of lists of values (len = cols). Returns svg string. ``fill(a) -> (rgb, opacity)``
    defaults to div_fill (AUROC); ``cell_marks[i][j]`` truthy draws a dot in the cell."""
    fill = fill or div_fill
    nr, nc = len(rows), len(col_labels)
    W = max(left + nc * cell + 8, left + (len(title) * 6.2 if title else 0)); H = top + nr * cell + 22
    s = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="{esc(title or "heatmap")}" style="max-width:{W}px">']
    if title: s.append(f'<text x="{left}" y="12" class="t2 sm">{esc(title)}</text>')
    for i, r in enumerate(rows):
        y = top + i * cell
        lab = esc(row_labels[i])
        mark = ''
        if row_marks and row_marks[i]: mark = f'<circle cx="{left-6}" cy="{y+cell/2}" r="2.2" class="ctrl"/>'
        s.append(f'<text x="{left-10}" y="{y+cell*0.75}" text-anchor="end" class="t2 xs mono">{lab}</text>{mark}')
        for j, a in enumerate(r):
            col, op = fill(a)
            x = left + j * cell
            s.append(f'<rect x="{x}" y="{y}" width="{cell-gap}" height="{cell-gap}" fill="{col}" fill-opacity="{op}" class="cellbg"><title>{lab} · {col_labels[j]} · {value_label} {a:.3f}</title></rect>' if a is not None and not (isinstance(a, float) and math.isnan(a)) else f'<rect x="{x}" y="{y}" width="{cell-gap}" height="{cell-gap}" class="cellna"/>')
            if cell_marks and cell_marks[i][j]:
                s.append(f'<circle cx="{x + (cell-gap)/2}" cy="{y + (cell-gap)/2}" r="1.8" class="ctrl"/>')
    for j, c in enumerate(col_labels):
        if j % label_every == 0:
            s.append(f'<text x="{left + j*cell + (cell-gap)/2}" y="{top + nr*cell + 14}" text-anchor="middle" class="t2 xs">{c}</text>')
    s.append('</svg>')
    return ''.join(s)

def legend_div():
    return ('<div class="legend"><span class="lg"><i style="background:rgb(42,120,214)"></i> AUROC &lt; 0.5: score higher in the <b>no-attempt</b> pile</span>'
            '<span class="lg"><i class="mid"></i> 0.5: no separation</span>'
            '<span class="lg"><i style="background:rgb(227,73,72)"></i> AUROC &gt; 0.5: score higher in the <b>attempted</b> pile</span>'
            '<span class="lg">saturation = |AUROC − 0.5|, full at 0.35</span></div>')

def lines(series, xs, ylim, W=760, H=260, ylab='AUROC', band=None, hlines=(), xlab='layer', title=None, legend=True, xticks=None):
    """series: list of dict(name, ys, cls). band: (lo,hi) shaded. hlines: list of (y,label,cls).
    The legend sits in its own row(s) under the title and wraps, so it never overlaps the plot."""
    # legend layout first: rows of items, each 22px line + text
    rows = []
    if legend:
        row, lx = [], 0
        for sr in series:
            w = 30 + 6.6 * len(sr['name']) + 16
            if lx + w > W - 60 and row:
                rows.append(row); row, lx = [], 0
            row.append((sr, lx)); lx += w
        if row: rows.append(row)
    leg_h = 16 * len(rows)
    L, R, T, B = 52, 16, 22 + leg_h + 6, 40
    pw, ph = W - L - R, H - T - B
    y0, y1 = ylim
    def X(i): return L + pw * (i / (len(xs) - 1))
    def Y(v): return T + ph * (1 - (v - y0) / (y1 - y0))
    s = [f'<svg viewBox="0 0 {W} {H}" width="100%" style="max-width:{W}px" role="img" aria-label="{esc(title or ylab)}">']
    if title: s.append(f'<text x="{L}" y="14" class="t2 sm">{esc(title)}</text>')
    for ri, row in enumerate(rows):
        yy = 22 + ri * 16 + 6
        for sr, lx in row:
            s.append(f'<line x1="{L+lx}" x2="{L+lx+22}" y1="{yy}" y2="{yy}" class="ln {sr["cls"]}"/><circle cx="{L+lx+11}" cy="{yy}" r="2.4" class="pt {sr["cls"]}"/><text x="{L+lx+28}" y="{yy+4}" class="t1 xs">{esc(sr["name"])}</text>')
    if band: s.append(f'<rect x="{L}" y="{Y(band[1])}" width="{pw}" height="{Y(band[0])-Y(band[1])}" class="band"/>')
    for t_ in np.linspace(y0, y1, 5):
        s.append(f'<line x1="{L}" x2="{L+pw}" y1="{Y(t_)}" y2="{Y(t_)}" class="grid"/><text x="{L-6}" y="{Y(t_)+4}" text-anchor="end" class="t2 xs">{t_:.2f}</text>')
    for (y, lab, cls) in hlines:
        s.append(f'<line x1="{L}" x2="{L+pw}" y1="{Y(y)}" y2="{Y(y)}" class="{cls}"/>')
        if lab: s.append(f'<text x="{L+pw}" y="{Y(y)-4}" text-anchor="end" class="t2 xs">{esc(lab)}</text>')
    xt = xticks or [i for i in range(len(xs)) if i % 5 == 0 or i == len(xs)-1]
    for i in xt:
        s.append(f'<text x="{X(i)}" y="{H-18}" text-anchor="middle" class="t2 xs">{xs[i]}</text>')
    s.append(f'<text x="{L+pw/2}" y="{H-4}" text-anchor="middle" class="t2 xs">{esc(xlab)}</text>')
    s.append(f'<text transform="translate(12,{T+ph/2}) rotate(-90)" text-anchor="middle" class="t2 xs">{esc(ylab)}</text>')
    for sr in series:
        pts = [(X(i), Y(v)) for i, v in enumerate(sr['ys']) if v is not None and not (isinstance(v, float) and math.isnan(v))]
        d = 'M' + ' L'.join(f'{x:.1f},{y:.1f}' for x, y in pts)
        s.append(f'<path d="{d}" class="ln {sr["cls"]}" fill="none"/>')
        for x, y in pts: s.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.2" class="pt {sr["cls"]}"/>')
    s.append('</svg>')
    return ''.join(s)


def hist(values, bins, W=560, H=220, xlab='', vlines=(), title=None):
    counts, edges = np.histogram(values, bins=bins)
    L, R, T, B = 56, 16, 26, 36; pw, ph = W - L - R, H - T - B
    x0, x1 = edges[0], edges[-1]; cmax = counts.max()
    def X(v): return L + pw * (v - x0) / (x1 - x0)
    def Y(c): return T + ph * (1 - c / cmax)
    s = [f'<svg viewBox="0 0 {W} {H}" width="100%" style="max-width:{W}px" role="img" aria-label="{esc(title or xlab)}">']
    if title: s.append(f'<text x="{L}" y="14" class="t2 sm">{esc(title)}</text>')
    for c, a, b in zip(counts, edges[:-1], edges[1:]):
        s.append(f'<rect x="{X(a)+0.5}" y="{Y(c)}" width="{max(X(b)-X(a)-1,1)}" height="{T+ph-Y(c)}" class="bar"/>')
    for vi, (v, lab, cls) in enumerate(vlines):
        s.append(f'<line x1="{X(v)}" x2="{X(v)}" y1="{T}" y2="{T+ph}" class="{cls}"/><text x="{X(v)+4}" y="{T+12+14*vi}" class="t1 xs">{esc(lab)}</text>')
    for t in np.linspace(x0, x1, 6):
        s.append(f'<text x="{X(t)}" y="{H-14}" text-anchor="middle" class="t2 xs">{t:.2f}</text>')
    s.append(f'<text x="{L+pw/2}" y="{H-2}" text-anchor="middle" class="t2 xs">{esc(xlab)}</text>')
    s.append(f'<text x="{L-6}" y="{T+4}" text-anchor="end" class="t2 xs">{cmax}</text><text x="{L-6}" y="{T+ph}" text-anchor="end" class="t2 xs">0</text>')
    s.append(f'<text transform="translate(10,{T+ph/2}) rotate(-90)" text-anchor="middle" class="t2 xs">count of shuffles</text>' if 'shuffle' in (xlab or '') else f'<text transform="translate(10,{T+ph/2}) rotate(-90)" text-anchor="middle" class="t2 xs">count of cells</text>')
    s.append('</svg>')
    return ''.join(s)

def bars(groups, W=620, H=200, title=None, L=80, R=16):
    """groups: list of (label, [(name, value, cls)]); L = label column width, R = right margin for the value text"""
    T, B = 26, 30; pw, ph = W - L - R, H - T - B
    vmax = max(v for _, items in groups for _, v, _ in items)
    ng = len(groups); nb = max(len(it) for _, it in groups)
    gh = ph / ng; bh = gh / (nb + 1)
    s = [f'<svg viewBox="0 0 {W} {H}" width="100%" style="max-width:{W}px" role="img" aria-label="{esc(title or "bars")}">']
    if title: s.append(f'<text x="{L}" y="14" class="t2 sm">{esc(title)}</text>')
    for gi, (glab, items) in enumerate(groups):
        gy = T + gi * gh
        s.append(f'<text x="{L-8}" y="{gy+gh/2+4}" text-anchor="end" class="t1 sm">{esc(glab)}</text>')
        for bi, (name, v, cls) in enumerate(items):
            y = gy + bh * (bi + 0.5); w = pw * v / vmax
            s.append(f'<rect x="{L}" y="{y}" width="{w:.1f}" height="{bh-2}" class="bar {cls}" rx="2"/>')
            s.append(f'<text x="{L+w+6}" y="{y+bh*0.72}" class="t1 xs">{esc(name)} {v}</text>')
    s.append('</svg>')
    return ''.join(s)


def strip(vals_a, vals_b, W=560, H=165, FLOOR=None, labels=('100 lexicon tokens', '50 random controls')):
    L, R = 110, 16; pw = W - L - R
    x0, x1 = 0.0, 0.36
    def X(v): return L + pw * (v - x0) / (x1 - x0)
    s = [f'<svg viewBox="0 0 {W} {H}" width="100%" style="max-width:{W}px" role="img" aria-label="lexicon vs random controls">']
    s.append(f'<text x="{L}" y="14" class="t2 sm">Best-layer |AUROC − 0.5| per token, 64 tokens before the code</text>')
    for row, (name, vals, cls) in enumerate([(labels[0], vals_a, 's1'), (labels[1], vals_b, 's2')]):
        y = 48 + row * 40
        s.append(f'<text x="{L-8}" y="{y+4}" text-anchor="end" class="t1 sm">{name}</text>')
        for v in vals: s.append(f'<circle cx="{X(v):.1f}" cy="{y}" r="3" class="pt {cls}" fill-opacity="0.55"/>')
        med = float(np.median(vals)); s.append(f'<line x1="{X(med)}" x2="{X(med)}" y1="{y-12}" y2="{y+12}" class="medline"/><text x="{X(med)}" y="{y-15}" text-anchor="middle" class="t2 xs">median {med:.3f}</text>')
    if FLOOR is not None: s.append(f'<line x1="{X(FLOOR)}" x2="{X(FLOOR)}" y1="30" y2="110" class="vline"/><text x="{X(FLOOR)+4}" y="122" class="t2 xs">floor {FLOOR:.3f}</text>')
    for t in np.linspace(x0, x1, 7): s.append(f'<text x="{X(t)}" y="{H-18}" text-anchor="middle" class="t2 xs">{t:.2f}</text>')
    s.append(f'<text x="{L+pw/2}" y="{H-4}" text-anchor="middle" class="t2 xs">best-layer |AUROC − 0.5| for the token (one dot per token)</text>')
    s.append('</svg>'); return ''.join(s)


CSS = '''
<style>
:root{--bg:#f4f3ef;--card:#fbfaf7;--ink:#1a1916;--ink2:#5b594f;--rule:#d8d5cc;--accent:#1f5f8b;--s1:#2a78d6;--s2:#eb6834;--s3:#1baf7a;--band:rgba(90,89,79,.10);--midcell:#e4e2da;--code:#eeece5;color-scheme:light}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#171716;--card:#1f1f1d;--ink:#f0eee7;--ink2:#b9b7ac;--rule:#3a3934;--accent:#7fb3e0;--s1:#3987e5;--s2:#d95926;--s3:#199e70;--band:rgba(200,198,185,.10);--midcell:#34332f;--code:#26261f;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#171716;--card:#1f1f1d;--ink:#f0eee7;--ink2:#b9b7ac;--rule:#3a3934;--accent:#7fb3e0;--s1:#3987e5;--s2:#d95926;--s3:#199e70;--band:rgba(200,198,185,.10);--midcell:#34332f;--code:#26261f;color-scheme:dark}
body{background:var(--bg);color:var(--ink);font-family:"IBM Plex Sans",system-ui,sans-serif;font-size:16px;line-height:1.55;padding-inline:20px;padding-block:32px 80px}
.wrap{max-width:860px;margin:0 auto}
h1,h2,h3{font-family:"Fraunces","Iowan Old Style",Georgia,serif;text-wrap:balance;line-height:1.15;margin:0}
h1{font-size:2.3rem;font-weight:600;letter-spacing:-.01em}
h2{font-size:1.5rem;font-weight:600;margin-top:3rem;padding-top:1rem;border-top:1px solid var(--rule)}
h3{font-size:1.15rem;font-weight:600;margin-top:1.8rem}
p{max-width:68ch;margin:.8rem 0}
.byline{color:var(--ink2);font-size:.95rem;margin-top:.6rem}
.eyebrow{font-size:.75rem;letter-spacing:.12em;text-transform:uppercase;color:var(--ink2);margin-bottom:.8rem}
.abstract{border-left:3px solid var(--accent);padding-left:1rem;margin:1.6rem 0;max-width:70ch}
.abstract p{margin:.5rem 0}
.toc{columns:2;column-gap:2rem;font-size:.92rem;margin:1.2rem 0 0;padding:0;list-style:none;max-width:60ch}
.toc li{margin:.15rem 0;break-inside:avoid}
a{color:var(--accent)}
figure{margin:1.6rem 0;padding:0}
figcaption{font-size:.88rem;color:var(--ink2);margin-top:.5rem;max-width:72ch}
.fig{background:var(--card);border:1px solid var(--rule);border-radius:6px;padding:12px;overflow-x:auto}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:12px}
@media (max-width:720px){.grid2{grid-template-columns:1fr}.toc{columns:1}}
svg text{font-family:"IBM Plex Sans",system-ui,sans-serif;fill:var(--ink)}
svg .t2{fill:var(--ink2)} svg .t1{fill:var(--ink)} svg .xs{font-size:10px} svg .sm{font-size:11px}
svg .mono{font-family:"IBM Plex Mono",ui-monospace,monospace}
svg .cellna{fill:var(--midcell)} svg .cellbg{stroke:none}
svg .ctrl{fill:var(--ink2)}
svg .grid{stroke:var(--rule);stroke-width:1} svg .zero{stroke:var(--ink2);stroke-width:1;stroke-dasharray:3 3}
svg .band{fill:var(--band)}
svg .ln{stroke-width:2;stroke-linejoin:round} svg .ln.s1{stroke:var(--s1)} svg .ln.s2{stroke:var(--s2)} svg .ln.s3{stroke:var(--s3)}
svg .pt.s1{fill:var(--s1)} svg .pt.s2{fill:var(--s2)} svg .pt.s3{fill:var(--s3)}
svg .bar{fill:var(--s1)} svg .bar.s2{fill:var(--s2)} svg .bar.s3{fill:var(--s3)}
svg .vline{stroke:var(--ink);stroke-width:1.5;stroke-dasharray:4 3} svg .vline2{stroke:var(--s2);stroke-width:2}
svg .medline{stroke:var(--ink);stroke-width:1.5}
.legend{display:flex;flex-wrap:wrap;gap:.6rem 1.4rem;font-size:.85rem;color:var(--ink2);margin:.4rem 0 0}
.lg i{display:inline-block;width:12px;height:12px;border-radius:2px;vertical-align:-1px;margin-right:4px}
.lg i.mid{background:var(--midcell);border:1px solid var(--rule)}
.tbl{overflow-x:auto;margin:1rem 0}
table{border-collapse:collapse;font-size:.9rem;font-variant-numeric:tabular-nums;min-width:420px}
th,td{padding:.35rem .7rem;text-align:left;border-bottom:1px solid var(--rule);vertical-align:top}
th{font-weight:600;color:var(--ink2);font-size:.8rem;letter-spacing:.04em;text-transform:uppercase}
td.dim,th.dim{color:var(--ink2)}
.mono,code{font-family:"IBM Plex Mono",ui-monospace,monospace;font-size:.88em}
pre{background:var(--code);border-radius:6px;padding:.9rem 1rem;overflow-x:auto;font-size:.85rem;line-height:1.5}
.eq{font-family:"IBM Plex Mono",ui-monospace,monospace;background:var(--code);border-radius:6px;padding:.7rem 1rem;margin:.8rem 0;overflow-x:auto;font-size:.92rem;max-width:72ch}
.kv{display:grid;grid-template-columns:max-content 1fr;gap:.3rem 1.2rem;font-size:.92rem;max-width:72ch}
.callout{background:var(--card);border:1px solid var(--rule);border-radius:6px;padding:.9rem 1.1rem;max-width:72ch;margin:1rem 0}
.callout p{margin:.3rem 0}
ol,ul{max-width:70ch;padding-left:1.3rem}
li{margin:.3rem 0}
.small{font-size:.9rem;color:var(--ink2)}
.callout{border-left:4px solid var(--accent);background:var(--card);padding:12px 16px;margin:16px 0;border-radius:6px}.callout.warn{border-left-color:#e34948}.callout p{margin:0}
</style>
'''

FONTS = '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,600&family=IBM+Plex+Sans:ital,wght@0,400;0,500;0,600;1,400&family=IBM+Plex+Mono:wght@400;500&display=swap">'

