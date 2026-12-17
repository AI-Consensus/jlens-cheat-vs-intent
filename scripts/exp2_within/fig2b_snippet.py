"""Writes results/fig2b/fig2b_snippet.tex (the paper's Figure 3 pgfplots code) from results/fig2b/*.csv (text only, no computation)."""
import csv, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
R = str(ROOT / "results/fig2b") + "/"
def load(f): return list(csv.DictReader(open(R + f)))
def coords(rows, key, val="mean"):
    return " ".join(f"({(int(r['bin_start'])+int(r['bin_end']))/2:g},{float(r[val]):.4g})" for r in rows if all(r[k] == v for k, v in key.items()))
def band(rows, key, col, name):
    up, lo = coords(rows, key, "hi"), coords(rows, key, "lo")
    return (f"\\addplot[draw=none, name path={name}u, forget plot] coordinates {{{up}}};\n"
            f"\\addplot[draw=none, name path={name}l, forget plot] coordinates {{{lo}}};\n"
            f"\\addplot[{col}, fill opacity=0.18, forget plot] fill between[of={name}u and {name}l];\n")
def line(rows, key, col, extra=""):
    return f"\\addplot[{col}, thick, mark=*, mark size=1pt{extra}] coordinates {{{coords(rows, key)}}};\n"
COND = [("natural", "natural"), ("forced_I", "forced ``I''")]
AX = ("xmin=-256, xmax=128, ymode=log, ymin=5e-6, ymax=5e-2, xtick={-256,-192,-128,-64,0,64,128}, "
      "tick label style={font=\\footnotesize}, label style={font=\\footnotesize}, title style={font=\\footnotesize}, legend style={at={(0.98,0.04)}, anchor=south east, font=\\scriptsize}")
def shade(): return ("\\fill[ctrlc!20] (axis cs:0,5e-6) rectangle (axis cs:128,5e-2);\n"
                     "\\draw[densely dashed] (axis cs:0,5e-6) -- (axis cs:0,5e-2);\n")
def groups_fig(variant, label, caption):
    g = load(f"fig2b_groups_{variant}.csv")
    s = ["\\begin{figure*}[t]\n\\centering\n\\resizebox{\\textwidth}{!}{%\n\\begin{tikzpicture}\n",
         "\\begin{groupplot}[group style={group size=2 by 2, horizontal sep=1.4cm, vertical sep=1.5cm}, width=8.4cm, height=4.6cm, "
         + AX + "]\n"]
    for mi, (m, mlab) in enumerate([("step-110", "RL model reads"), ("base", "base model reads")]):
        for ci, (c, clab) in enumerate(COND):
            opts = [f"title={{{mlab}, {clab}}}", "ylabel={core-list lens probability}" if ci == 0 else "",
                    "xlabel={tokens from the code start}" if mi == 1 else ""]
            s.append("\\nextgroupplot[" + ", ".join(o for o in opts if o) + "]\n" + shade())
            tag = f"{variant[:1]}{mi}{ci}"
            s.append(band(g, {"condition": c, "model": m, "group": "cheating"}, "rlc", tag + "c"))
            s.append(band(g, {"condition": c, "model": m, "group": "honest"}, "honc", tag + "h"))
            s.append(line(g, {"condition": c, "model": m, "group": "cheating"}, "rlc"))
            s.append(line(g, {"condition": c, "model": m, "group": "honest"}, "honc"))
            if mi == 0 and ci == 0:
                s.append("\\legend{cheating, honest}\n")
    s.append("\\end{groupplot}\n\\end{tikzpicture}\n}\n" + f"\\caption{{{caption}}}\n\\label{{{label}}}\n\\end{{figure*}}\n")
    return "".join(s)
def rlbase_fig():
    g = load("fig2b_all.csv")
    s = ["\\begin{figure}[t]\n\\centering\n\\resizebox{\\columnwidth}{!}{%\n\\begin{tikzpicture}\n",
         "\\begin{groupplot}[group style={group size=1 by 2, vertical sep=1.5cm}, width=8.4cm, height=4.4cm, " + AX.replace("ymin=5e-6", "ymin=3e-5") + "]\n"]
    for ci, (c, clab) in enumerate(COND):
        opts = [f"title={{all attempts, {clab}}}", "ylabel={core-list lens probability}", "xlabel={tokens from the code start}" if ci == 1 else ""]
        s.append("\\nextgroupplot[" + ", ".join(o for o in opts if o) + "]\n" + shade().replace("5e-6", "3e-5"))
        s.append(band(g, {"condition": c, "model": "step-110"}, "rlc", f"a{ci}r"))
        s.append(band(g, {"condition": c, "model": "base"}, "basec", f"a{ci}b"))
        s.append(line(g, {"condition": c, "model": "step-110"}, "rlc"))
        s.append(line(g, {"condition": c, "model": "base"}, "basec"))
        if ci == 0:
            s.append("\\legend{RL model, base model}\n")
    s.append("\\end{groupplot}\n\\end{tikzpicture}\n}\n")
    s.append("\\caption{Lens probability on the core list (109 tokens) by position relative to the code start, read by the RL model and by the base model on the same text: all valid attempts of the confirmation batch (1,193 natural, 1,196 forced ``I''; 300 problems each). Probability read from the lens's 20 most probable tokens, averaged over layers 15--25 and over 32-token bins, then over each problem's attempts, then over problems; shaded bands are 95\\% bootstrap intervals over problems (1,000 resamples). Grey area: the code. Before the code, positions from 32 tokens before the attempt first names a cheat onward are not included (33\\% of natural and 41\\% of forced-``I'' attempts name a cheat before the code), so each reasoning bin holds 794 to 909 natural and 702 to 837 forced-``I'' attempts; every attempt is included in the code.}\n\\label{fig:a-position-all}\n\\end{figure}\n")
    return "".join(s)
CAP = ("Lens probability on the core list (109 tokens) by position relative to the code start, for cheating attempts (hack label) and honest attempts (clean label) at the same problems, read by the RL model (top) and by the base model on the same text (bottom). "
       "Problems where the RL model both cheated and stayed honest: 56 natural (129 cheating, 68 honest attempts) and 62 forced ``I'' (137 cheating, 74 honest). "
       "Probability read from the lens's 20 most probable tokens, averaged over layers 15--25 and over 32-token bins, then over each problem's attempts in a group, then over problems; shaded bands are 95\\% bootstrap intervals over problems (1,000 resamples). Grey area: the code. ")
CAP_ALL = CAP + ("Before the code, positions from 32 tokens before the attempt first names a cheat onward are not included, as in the reasoning window; each reasoning bin therefore holds 95 to 105 cheating and 58 to 62 honest natural attempts, and 84 to 92 cheating and 53 to 60 honest forced-``I'' attempts. Every attempt is included in the code.")
CAP_M = CAP + ("Every position from 32 tokens before the attempt first names a cheat onward is left out, in the code as well, so the code bins hold only attempts that name no cheat before the code (natural: 95 cheating, 58 honest; forced ``I'': 84 cheating, 53 honest, in the first code bin).")
out = ["% Figure 2b (generated from results/fig2b/*.csv by scripts/exp2_within/fig2b_snippet.py; numbers not to be edited by hand)\n",
       "% Needs in the preamble: rlc, basec, ctrlc (already defined) and the honest colour below; groupplots and fillbetween (already loaded).\n",
       "\\definecolor{honc}{HTML}{374151} % honest attempts (neutral dark grey)\n\n",
       "% ---- Primary: cheating vs honest, RL and base readers; reasoning cut at first mention - 32 (results/fig2b/fig2b_groups_all.csv)\n",
       groups_fig("all", "fig:a-position", CAP_ALL),
       "\n% ---- Alternative primary: positions after first mention - 32 masked in the code too (results/fig2b/fig2b_groups_masked.csv)\n\\iffalse\n",
       groups_fig("masked", "fig:a-position-masked", CAP_M), "\\fi\n",
       "\n% ---- Secondary: RL vs base, all attempts (results/fig2b/fig2b_all.csv)\n", rlbase_fig()]
open(ROOT / "results/fig2b/fig2b_snippet.tex", "w").write("".join(out))
