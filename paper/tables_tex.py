"""LaTeX tables and figure bodies of the main paper, from ``data/*.csv``.

    python -m paper.tables_tex                       # all of them
    python -m paper.tables_tex <name> [<name> ...]   # e.g. pvs openqa, into paper/<table>.tex
"""

import os

import pandas as pd


PVS_COLS = ["bad", "pvs-imagine", "pvs-paraphrase", "pvs-literal", "pvs-report", "pvs-caption"]


def pvs():
    """tab:pvs: the reward of every candidate in every domain, the pick, and its stability."""
    r, st = pd.read_csv("data/pvs_rewards.csv"), pd.read_csv("data/pvs_stability.csv")
    body, means = [], []
    for dom, g in r.groupby("domain", sort=False):
        g = g.set_index("candidate")
        pick = g.index[g.picked.astype(bool)][0]
        cells = [f"{100 * g.reward_cr1[c]:.1f}" if c in g.index else "--" for c in PVS_COLS]
        cells = [rf"\textbf{{{x}}}" if c == pick else x for x, c in zip(cells, PVS_COLS)]
        s_ = st[st.domain == dom]
        ns = sorted(s_.n_pairs.unique())
        w = lambda n, c: s_[(s_.n_pairs == n) & (s_.candidate == c)].win_rate.sum()  # noqa: E731
        bad = " / ".join(f"{w(n, 'bad'):.2f}".lstrip("0") for n in (ns[0], 100, ns[-1])) if ns else "--"
        won = f"{w(ns[-1], pick):.2f}" if ns else "--"
        gain = f"{100 * (g.reward_cr1[pick] - g.reward_cr1['bad']) / g.reward_cr1['bad']:.0f}"
        body.append(f"{dom} & " + " & ".join(cells) + f" & {gain} & {bad} & {won}".replace(" 0.", " .") + r" \\")
        means.append([w(ns[0], "bad"), w(100, "bad"), w(ns[-1], "bad"), w(ns[-1], pick)] if ns else None)
    m = [sum(x[i] for x in means if x) / sum(1 for x in means if x) for i in range(4)]
    body += [r"\midrule", "mean & & & & & & & & " + " / ".join(f"{x:.2f}".lstrip("0") for x in m[:3]) + f" & {m[3]:.2f}".replace(" 0.", " .") + r" \\"]
    head = [
        r"\begin{table*}[t]", r"\centering\small",
        r"\caption{\textbf{What Platonic View Search picks, and how stably.} Reward of the five generic prompts and of bad views "
        r"in every domain. Each candidate trains a BERT-S JEPA with one recipe. The reward is the R@1 ($\times$100) over the distinct "
        r"texts through one rotation, on validation pairs only, averaged over five random halvings (\texttt{platonic/domain.py reward}). "
        r"Bold: the pick (ties broken by mutual 10-NN). Gain: the pick's reward over that of bad views, in percent. Right: how often "
        r"bad views, and the pick, have the highest reward on random subsets of 25, 100 and all validation pairs (50 draws, one "
        r"halving each; \texttt{platonic/domain.py stability}). Last row: means over the domains. On photographs, the photo wording "
        r"of the Wikipedia runs of \cref{sec:scale} scores 20.0, within noise of the generic imagine prompt. We observe that "
        r"\emph{the pick beats bad views in every domain, while the generic prompts are often within noise of one another}.}",
        r"\label{tab:pvs}", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lccccccc|cc}", r"\toprule",
        r" & \multicolumn{6}{c}{reward of each candidate $\uparrow$} & gain & bad views win & pick wins\\",
        r"Domain & bad views & imagine & paraphrase & literal & report & caption & (\%) & 25 / 100 / all pairs & all pairs\\",
        r"\midrule",
    ]  # fmt: skip
    tail = [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    open("paper/pvs.tex", "w").write("\n".join(head + body + tail) + "\n")


def views_main(domains=("remote_sensing", "molecules"), words=28):
    """tab:views_main: one text and two of its views in two domains."""
    import json
    import sys

    sys.path.insert(0, os.getcwd())
    from paper.analysis import tex

    g = json.load(open("data/views_gallery.json"))
    body = []
    for d in domains:
        e = g[d]["examples"][0]
        body.append(
            rf"\multicolumn{{2}}{{l}}{{\emph{{{tex(g[d]['title'].split(':')[0])}}} (pick: \texttt{{{g[d]['prompt_name']}}})}}\\"
        )
        body.append(rf"{g[d]['source_name']} & {tex(e['source'], words)}\\")
        body += [rf"View {k} & {tex(v, words)}\\" for k, v in enumerate(e["views"][1:3], 1)]
        body.append(r"\midrule")
    head = [
        r"\begin{table}[t]", r"\centering\footnotesize",
        r"\caption{\textbf{Platonic views, as selected by PVS.} One text and two of its views in two domains. The views are "
        r"written by the generic prompt that PVS picked (\cref{tab:pvs}). \Cref{app:gallery} shows every domain "
        r"(\texttt{paper/analysis.py gallery}).}",
        r"\label{tab:views_main}", r"\begin{tabular}{@{}lp{6.4cm}@{}}", r"\toprule",
    ]  # fmt: skip
    open("paper/views_main.tex", "w").write(
        "\n".join(head + body[:-1] + [r"\bottomrule", r"\end{tabular}", r"\end{table}"]) + "\n"
    )


def reasoning():
    """tab:reasoning: VQAv2 test accuracy from data/vqa.csv."""
    blocks = [("vqa", "VQAv2 (photographs), VQA accuracy", "platonic-q3", ["yes/no", "number", "other"],
               ["all", "yes/no", "number", "other"])]  # fmt: skip
    lines = []
    for bench, title, side, types, heads in blocks:
        f = f"data/{bench}.csv"
        if not os.path.exists(f):
            continue
        d = pd.read_csv(f)

        def get(method, k=None):
            r = d[(d.method == method) & ((d.pairs == k) if k is not None else True)]
            return None if r.empty else r.iloc[0]

        rows = [("Qwen3.8 text, question alone", get("llm-none", 0)), ("gpt-oss, question alone", get("llm-none@gptoss", 0))]
        if bench == "vqa":
            rows += [("gpt-oss, nearest caption (10)", get("llm-nn@gptoss", 10)), ("gpt-oss, nearest caption (1{,}000)", get("llm-nn@gptoss", 1000)),
                     (r"\textbf{ours} + gpt-oss, our caption (10)", get("llm-caption@gptoss", 10)),
                     (r"\textbf{ours} + gpt-oss, our caption (1{,}000)", get("llm-caption@gptoss", 1000))]  # fmt: skip
        rows += [(f"{m} out of the box", get(f"vlm-{m.lower()}-zs", 0)) for m in ("Qwen3.8-27B", "Gemma-4-31B")]
        ft = d[d.method.str.startswith("vlm-") & ~d.method.str.endswith("-zs")]
        for k in (10, 100, 300):
            r = ft[ft.pairs == k]
            if len(r):
                rows.append((f"best VLM fine-tuned ({k})", r.loc[r.test.idxmax()]))
        rows += [("same decoder, no input", get(f"{side}:prior", 10)),
                 ("same decoder, nearest pair (100)", get(f"{side}:copy-nn", 100))]  # fmt: skip
        rows += [(r"\textbf{ours} (" + (f"{k:,}".replace(",", "{,}")) + ")", get(f"{side}:ours", k)) for k in (10, 100, 1000, 3000, 10000, 82783)]
        rows += [("same decoder, photo's own caption", get(f"{side}:oracle", 0))]
        rows = [(n, r) for n, r in rows if r is not None]
        if not rows:
            continue
        cols = ["test"] + [f"test_{t}" for t in types]
        lines.append(f"\\multicolumn{{5}}{{l}}{{\\emph{{{title}}}}}\\\\")
        lines.append(" & " + " & ".join(heads) + "\\\\")
        lines.append("\\midrule")
        for n, r in rows:
            lines.append(n + " & " + " & ".join(f"{r[c]:.1f}" for c in cols) + "\\\\")
        lines.append("\\midrule")
    body = "\n".join(lines[:-1]) if lines else ""
    tex = ("\\begin{table}[t]\n\\centering\\footnotesize\n\\caption{\\textbf{Reasoning with no image--text "
           "model.} Test VQAv2 accuracy, in percent. Ours: the decoder reads the input through the map chosen on validation, either "
           "the rotation or the anchored alignment, fitted on the number of pairs in parentheses. The decoder is trained on text alone "
           "and never reads an image. The last row feeds it the embedding of the photo's own caption instead of the mapped input "
           "(\\texttt{scripts/vqa.py}).}\n\\label{tab:reasoning}\n\\setlength{\\tabcolsep}{2.5pt}\n"
           "\\begin{tabular}{lcccc}\n\\toprule\n" + body + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    open("paper/reasoning_table.tex", "w").write(tex)
    print(tex)


def _random(d):
    """The rows of random draws of the pairs: without the pairs chosen from the anchor (draws >= 100) and their means."""
    from platonic.qa import draw_base

    return d[~d.method.astype(str).map(lambda m: "-sel" in m or str(draw_base(m)[0]).endswith("-sel"))]


def openqa():
    """tab:openqa: open questions with 10 pairs, from data/openqa_blind.csv and data/dynqa.csv; below each benchmark, the
    means over the three selections of 10 pairs chosen from the anchor (``-sel-draws``)."""
    from platonic.qa import draw_base

    rows, sels = [], []
    for name, f, dom in (("Simulations", "data/openqa_blind.csv", "physics"), ("One run's dynamics", "data/dynqa.csv", None)):  # fmt: skip
        if not os.path.exists(f):
            continue
        d = _random(pd.read_csv(f))
        d = d[d.domain == dom] if dom else d
        t = d.set_index("method")
        get = lambda m: t.test.get(m)  # noqa: E731
        if dom:
            dec = max(("q3-rotation", "q3-ridge"), key=lambda x: t.val.get(f"{x}-k10-draws", -1))
            prior, decs = get("q3-prior-k0-d0"), (get(f"{dec}-k10-d0"), get(f"{dec}-k10-draws"))
        else:
            prior, decs = get("slotn3-prior-k0-d0"), (get("slotn3-ours-k10-d0"), get("slotn3-ours-k10-draws"))
        zs = d[d.method.str.startswith("vlm-") & d.method.str.endswith("-zs")].test
        mine = d.method.map(lambda m: draw_base(m)[0] is not None and m.startswith("vlm-"))  # on our own pairs
        ft = d[d.method.str.startswith("vlm-") & d.method.str.endswith("-ft") & ~mine].test
        ft = (ft.max() if len(ft) else None, None)
        mt = t.test[t.index.str.startswith("vlm-") & t.index.str.endswith("-k10-ft-matched-draws")]  # mean over our three draws
        if len(mt):
            base = mt.idxmax()[: -len("-draws")]
            ft = (get(next(m for m in t.index if draw_base(m) == (base, 0))), mt.max())
        topk = (get("llm-topk@gptoss-k10"), get("llm-topk@gptoss-k10-draws"))
        gte = (get("llm-topkgte@gptoss-k10"), get("llm-topkgte@gptoss-k10-draws"))
        rand = (get("llm-rand5@gptoss-k10"), get("llm-rand5@gptoss-k10-draws"))
        rows.append((name, zs.max() if len(zs) else None, ft, get("llm-none@gptoss-k0"), prior, rand, decs, topk, gte, bool(len(mt))))
        s = pd.read_csv(f)
        s = (s[s.domain == dom] if dom else s).set_index("method").test
        sft = s[s.index.str.startswith("vlm-") & s.index.str.endswith("-k10-ft-matched-sel-draws")]
        sels.append((sft.max() if len(sft) else None, s.get(f"{dec if dom else 'slotn3-ours'}-k10-sel-draws"), s.get("llm-topk@gptoss-k10-sel-draws")))

    def num(x, best):
        if x is None or x != x:
            return "--"
        return (r"\textbf{%.1f}" if abs(x - best) < 0.05 else "%.1f") % x

    lines, on = [], {r[9] for r in rows if r[2][0] is not None}
    for (name, zs, ft, none, prior, rand, dec, topk, gte, matched), sel in zip(rows, sels):
        best = max(v for v in (zs, ft[0], none, prior, rand[0], dec[0], topk[0], gte[0]) if v is not None and v == v)
        pair = lambda v: num(v[0], best) + (f" ({v[1]:.1f})" if v[1] is not None and v[1] == v[1] else "")  # noqa: E731
        mark = "$^\\dagger$" if matched and on == {False, True} else ""
        lines.append(" & ".join([name, num(zs, best), pair(ft) + mark, num(none, best), num(prior, best), pair(rand), pair(dec), pair(topk), pair(gte)]) + r"\\")
        par = lambda v: "--" if v is None or v != v else f"({v:.1f})"  # noqa: E731
        lines.append(rf"\quad selected pairs & & {par(sel[0])} & & & & {par(sel[1])} & {par(sel[2])} & --\\")
    tuned = ("LoRA-fine-tuned on the questions of the same 10 pairs as ours (first draw and, in parentheses, averaged over our three draws)"
             if on == {True} else "LoRA-fine-tuned on the questions of 10 pairs (one draw, other than ours"
             + ("; $^\\dagger$: on our own pairs, first draw and, in parentheses, averaged over our three draws" if True in on else "") + ")")
    tex = ("\\begin{table*}[t]\n\\centering\\footnotesize\n\\caption{\\textbf{Open questions with 10 pairs.} Test score on blind questions about each input "
           "(\\texttt{scripts/openqa.py}, \\texttt{scripts/dynqa.py}). Two judges, gpt-oss-120b and Qwen3.8-27B, grade each answer "
           "from 0 to 10, and the score is their mean grade times ten. VLMs read the input (best of Qwen3.8-27B and Gemma-4-31B), "
           "out of the box or " + tuned + ". No input: gpt-oss-120b answers from the question alone, our decoder answers from its prior, "
           "and gpt-oss-120b reads five corpus descriptions drawn at random in the prompt of our reader. Ours: the readers see the "
           "input through one map fitted on 10 pairs, on the first of three draws and, in parentheses, averaged over the three draws. "
           "Last column: the same in-context reader with gte-base instead of our Platonic JEPA as the text side. Bold: best on the "
           "first draw. Selected pairs: chosen with the anchor (\\cref{app:selection}). --: not run.}\n\\label{tab:openqa}\n"
           "\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{lcccccccc}\n\\toprule\n"
           " & \\multicolumn{2}{c}{VLM reading the input} & \\multicolumn{3}{c}{no input} & \\multicolumn{2}{c}{\\textbf{ours}, through the map} & control\\\\\n"
           "\\cmidrule(lr){2-3}\\cmidrule(lr){4-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-9}\n"
           " & out of the box & fine-tuned & gpt-oss & our decoder & gpt-oss, 5 random & our decoder & gpt-oss, top 5 & gte-base\\\\\n\\midrule\n"
           + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
    open("paper/openqa_table.tex", "w").write(tex)
    print(tex)


def noinput_floors():
    """data/noinput_floors.json: per curve, the best score of a caption that reads no input."""
    import json
    from pathlib import Path

    fl = json.load(open("runs/domains/robustness.json"))["floors"]
    metric = {"eeg": "stage_bal", "physics": "score", "wearable": "balanced", "lungsound": "macro_f1",
              "bioacoustics": "species_acc", "insectfrog": "species_acc"}  # fmt: skip
    out = {d: max(fl[d]["random_corpus"][m][0], fl[d]["constant"][m]) for d, m in metric.items() if d in fl}
    dc = pd.read_csv("data/domain_captions.csv")
    cons = dc[(dc["map"] == "consensus") & (dc.split == "test") & (dc.benchmark == "all")].set_index("domain").CIDEr
    out |= {"photo": 100 * cons["coco-karpathy"], "aerial": 100 * cons["remote_sensing"], "sound": 100 * cons["audiocaps"]}
    cx = pd.read_csv("data/cxr_findings.csv").set_index("method")
    out["cxr"] = float(cx.loc["no input (corpus consensus)", "macro_f1_abnormal"])
    Path("data/noinput_floors.json").write_text(json.dumps(out, indent=1))
    return out


TEX_UNICODE = {"‑": "-", "‐": "-", "–": "--", "—": "---", "−": "$-$", "≈": r"$\approx$", "×": r"$\times$",
               "→": r"$\to$", "°": r"$^\circ$", " ": " ", " ": " ", " ": "~", "‘": "`", "’": "'",
               "“": "``", "”": "''", "…": r"\dots{}", "≤": r"$\le$", "≥": r"$\ge$", "∝": r"$\propto$",
               "α": r"$\alpha$", "β": r"$\beta$", "γ": r"$\gamma$", "ζ": r"$\zeta$", "ν": r"$\nu$", "ρ": r"$\rho$",
               "τ": r"$\tau$", "μ": r"$\mu$", "σ": r"$\sigma$", "Δ": r"$\Delta$", "∞": r"$\infty$", "±": r"$\pm$",
               "⁰": r"$^0$", "¹": r"$^1$", "²": r"$^2$", "³": r"$^3$", "⁴": r"$^4$", "⁵": r"$^5$", "⁶": r"$^6$",
               "⁻": r"$^-$", "₁": r"$_1$", "₂": r"$_2$", "⋅": r"$\cdot$", "·": r"$\cdot$"}  # fmt: skip


def _tex_text(x, words=None):
    """Plain text as LaTeX, markdown dropped, cut at ``words`` words."""
    import re

    x = re.sub(r"\*\*|__|`|^#+\s*|^\s*[-*]\s+", "", str(x), flags=re.M).replace("\n", " ").strip()
    x = re.sub(r"(\d)\s*\^\s*\{?(-?\d+)\}?", "\\1\u0001\\2\u0002", x)  # 10^5 -> superscript
    x = re.sub("[⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+", lambda m: "\u0001" + m[0].translate(str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")) + "\u0002", x)
    if words and len(x.split()) > words:
        x = " ".join(x.split()[:words]).rstrip(",;:") + "…"
    out = []
    for c in x:
        if c in "\\{}%&#_$^~":
            out.append({"\\": r"\textbackslash{}", "^": r"\^{}", "~": r"\~{}"}.get(c, "\\" + c))
        elif c in TEX_UNICODE:
            out.append(TEX_UNICODE[c])
        elif c == "\u0001":
            out.append("$^{")
        elif c == "\u0002":
            out.append("}$")
        elif ord(c) < 256:
            out.append(c)
    return "".join(out)


#: per system, the field drawn and its colour map; window CLICK is always shown
MAIN = {"active_matter": "concentration", "euler": "density", "gray_scott": "B", "rayleigh_benard": "buoyancy", "shear_flow": "tracer",
        "turbulent_radiative_layer": "density", "viscoelastic": "c_zz"}  # fmt: skip
CMAP = {"active_matter": "viridis", "euler": "magma", "gray_scott": "cividis", "rayleigh_benard": "inferno", "shear_flow": "plasma",
        "turbulent_radiative_layer": "twilight_shifted", "viscoelastic": "cubehelix"}  # fmt: skip
NAMES = {"gray_scott": "Gray-Scott reaction-diffusion", "active_matter": "Active matter", "rayleigh_benard": "Rayleigh-Bénard convection",
         "shear_flow": "Shear flow", "turbulent_radiative_layer": "Turbulent radiative layer", "viscoelastic": "Viscoelastic instability",
         "euler": "Euler multi-quadrant gas dynamics"}  # fmt: skip
CLICK, FRAMES = "904f951351c375f6", 40
#: the VLM of the top half (fine-tuned on the same 10 pairs, draw 0)
SIM_VLM = ("Gemma-4-31B", "vlm-gemma-4-31b-v2lr1e-4-m0-k10-e14-ft")


def _windows(per_system=6):
    """Up to ``per_system`` test windows ``[{id, row, system}]`` per system whose last snapshot shows structure."""
    import json
    from pathlib import Path

    import numpy as np

    from platonic import domain
    from platonic.modalities.physics_dynamics import channels

    pairs, q = domain.pairs("physics"), pd.read_parquet("data/openqa_blind/physics/test.parquet")
    sysof = lambda r: json.loads(pairs.params.iloc[r])["system"]  # noqa: E731

    def visible(r, system):
        p = Path(pairs.path.iloc[r])
        f = np.asarray(np.load(p, mmap_mode="r")[-1, ..., channels(json.loads(p.with_suffix(".json").read_text())).index(MAIN[system])], float)
        lo, hi = np.percentile(f, 1), np.percentile(f, 99)
        return hi - lo > 1e-9 and np.clip((f - lo) / (hi - lo), 0, 1).std() > 0.12

    test, rng, out = sorted(set(q.row.tolist())), np.random.default_rng(0), []
    for s in sorted(MAIN):
        rows = [r for r in test if sysof(r) == s]
        got = [r for r in rows if Path(pairs.path.iloc[r]).stem == CLICK]
        for r in rng.permutation([r for r in rows if r not in got]):
            if len(got) == per_system:
                break
            if visible(int(r), s):
                got.append(int(r))
        out += [{"id": Path(pairs.path.iloc[r]).stem, "row": r, "system": s} for r in got]
    return out


def _poster(w, out):
    """Save window ``w``'s field at step t0+3, read from The Well over HTTP."""
    import fsspec
    import h5py
    import numpy as np
    from matplotlib import colormaps
    from PIL import Image

    m = pd.read_parquet("runs/domains_raw/physics/manifest.parquet").set_index("id").loc[w["id"]]
    with fsspec.filesystem("https").open(m.url, "rb", block_size=2 << 20) as fh, h5py.File(fh, "r") as f:
        d = f[f"t0_fields/{MAIN[w['system']]}"]
        s = int(min(max(m.t0 - FRAMES // 2 + 2, 0), max(d.shape[1] - FRAMES, 0)))
        clip = np.asarray(d[int(m.traj), s : s + FRAMES], float).transpose(0, 2, 1)[:, ::-1]
    lo, hi = np.percentile(clip, 1), np.percentile(clip, 99)
    rgb = colormaps[CMAP[w["system"]]](np.clip((clip[min(int(m.t0) + 3 - s, len(clip) - 1)] - lo) / max(hi - lo, 1e-12), 0, 1))
    im = Image.fromarray((rgb[..., :3] * 255).astype(np.uint8))
    im.thumbnail((360, 360), Image.LANCZOS)
    im.save(out)


def reasoning_examples(n=4, n_dyn=2, seed=0):
    """fig:reasoning_examples: random open questions with 10 pairs, answered by ours and by a fine-tuned VLM."""
    import json
    import re
    from pathlib import Path

    import numpy as np

    from platonic.qa import JUDGES, draw_base, score

    windows, rng = _windows(), np.random.default_rng(seed)
    systems = sorted({w["system"] for w in windows})
    rows, figdir, grades = [], Path("paper/figs/reasoning"), []
    figdir.mkdir(parents=True, exist_ok=True)

    def judged(jd, *methods):
        return {m: np.nanmean([[score(x) for x in json.loads((jd / f"{m}@{j}.json").read_text())] for j in JUDGES], 0) for m in methods}

    def row(w, q, ref, hyp, ours, og, vlm_text, vg):
        _poster(w, figdir / f"{w['id']}.png")
        g = lambda x: "--" if x is None or x != x else f"{x:.1f}"  # noqa: E731
        grades.append((og, vg))
        return (rf"\raisebox{{-\height}}{{\includegraphics[width=3.2cm,height=2.2cm]{{figs/reasoning/{w['id']}.png}}}}\newline{{\footnotesize {_tex_text(NAMES[w['system']])}}} & "
                rf"\textbf{{Q:}} {_tex_text(q)}\newline"
                rf"\textcolor{{black!60}}{{\textbf{{Reference:}} {_tex_text(ref, 28)}}}\newline"
                rf"\textcolor{{black!60}}{{\textbf{{Map's top hypothesis:}} {_tex_text(hyp, 22)}}}\newline"
                rf"\textcolor{{found}}{{\textbf{{Ours ({g(og)}/10):}}}} {_tex_text(ours, 32)}\newline"
                rf"\textcolor{{bad}}{{\textbf{{VLM ({g(vg)}/10):}}}} {_tex_text(vlm_text, 32)}\\[4pt]")

    first = lambda c: re.search(r"^1\. (.*)$", c[0]["content"], re.M)[1]  # noqa: E731
    # questions about the simulated system (val then test, as the answer files)
    od = Path("runs/openqa_blind/physics")
    q = pd.concat([pd.read_parquet(f"data/openqa_blind/physics/{s}.parquet") for s in ("val", "test")], ignore_index=True)
    hyp, ours = json.loads((od / "prompts-topk-k10.json").read_text()), json.loads((od / "answers-topk@gptoss-k10.json").read_text())
    vlm = {x["uid"]: x["pred"] for x in json.loads(Path(f"runs/domains/physics-oqa/{SIM_VLM[1]}.json").read_text())}
    grade = judged(od / "judge", "llm-topk@gptoss-k10", SIM_VLM[1])
    shown = set()
    for system in sorted(rng.choice(systems, size=n, replace=False)):
        mine = [w for w in windows if w["system"] == system]
        w = mine[rng.integers(len(mine))]
        idx = np.flatnonzero(((q.row == w["row"]) & (q.split == "test")).to_numpy())
        i = int(idx[rng.integers(len(idx))])
        rows.append(row(w, q.question[i], q.reference[i], first(hyp[i]), ours[i], grade["llm-topk@gptoss-k10"][i], vlm.get(q.uid[i], ""),
                        grade[SIM_VLM[1]][i]))  # fmt: skip
        shown.add(w["id"])
    res = pd.read_csv("data/openqa_blind.csv")
    res = res[res.domain == "physics"].set_index("method").test
    ours_s, vlm_s = res["llm-topk@gptoss-k10-draws"], res[res.index.str.startswith("vlm-") & res.index.str.endswith("-ft-matched-draws")].max()
    # questions about the dynamics of one window
    dq = pd.concat([pd.read_parquet(f"data/dynqa/{s}-qa.parquet") for s in ("val", "test")], ignore_index=True)
    stem = dq.path.map(lambda x: Path(x).stem)
    dd = _random(pd.read_csv("data/dynqa.csv")).set_index("method")
    mt = dd.test[dd.index.str.startswith("vlm-") & dd.index.str.endswith("-k10-ft-matched-draws")]
    base = mt.idxmax()[: -len("-draws")]
    dvlm = next(m for m in dd.index if draw_base(m) == (base, 0))
    jd = Path("runs/dynqa/judge")
    grade = judged(jd, "llm-topk@gptoss-k10", dvlm)
    said = lambda m, i: re.search(r"Assistant's answer: (.*?)\nScore the assistant", json.loads((jd / f"{m}.json").read_text())[i][0]["content"], re.S)[1]  # noqa: E731
    prompts = json.loads(Path("runs/dynqa/prompts-topk-k10.json").read_text())
    pool = [w for w in windows if w["id"] not in shown]
    dyn = []
    for k in sorted(rng.choice(len(pool), size=n_dyn, replace=False)):
        w = pool[k]
        idx = np.flatnonzero((stem == w["id"]).to_numpy() & (dq.split == "test").to_numpy())
        i = int(idx[rng.integers(len(idx))])
        h = "… " + first(prompts[i]).split(". ", 1)[1]
        dyn.append(row(w, dq.question[i], dq.reference[i], h, said("llm-topk@gptoss-k10", i), grade["llm-topk@gptoss-k10"][i],
                       said(dvlm, i), grade[dvlm][i]))  # fmt: skip
    ours_d, vlm_d = dd.test["llm-topk@gptoss-k10-draws"], mt.max()
    name = lambda m: {"qwen3.8-27b": "Qwen3.8-27B", "gemma-4-31b": "Gemma-4-31B"}[re.match(r"vlm-(.*?)-v\d", m)[1]]  # noqa: E731
    higher = sum(o > v for o, v in grades if o is not None and v is not None)
    lower = sum(o < v for o, v in grades if o is not None and v is not None)
    head = lambda t: rf"\multicolumn{{2}}{{@{{}}l}}{{\emph{{{t}}}}}\\[1pt]"  # noqa: E731
    tex = (r"\begin{figure*}[p]" "\n" r"\centering\footnotesize" "\n" r"\setlength{\tabcolsep}{4pt}" "\n"
           r"\begin{tabular}{>{\raggedright\arraybackslash}p{3.3cm}p{\dimexpr\textwidth-3.3cm-4\tabcolsep\relax}}" "\n" r"\toprule" "\n"
           + head("Questions about the simulated system") + "\n" + "\n\\midrule\n".join(rows) + "\n" r"\midrule\midrule" "\n"
           + head("Questions about the dynamics of one window") + "\n" + "\n\\midrule\n".join(dyn) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n"
           r"\caption{\textbf{Open questions about simulations, with 10 pairs.} All inputs are test windows of The Well from our "
           r"demo, and no model has seen them described. Top: questions about the simulated system. We draw " + f"{n}" r" of the "
           rf"seven systems at random (seed {seed}) and one window per system. Bottom: questions about the dynamics of one window. "
           rf"We draw {n_dyn} other windows at random. Each window has five questions, and we draw one, never by grade. We show the "
           r"reference answer and the first corpus description that the map retrieves, written for another window (at the bottom, "
           r"from its second sentence on). Ours is gpt-oss-120b reading five such descriptions. The VLM is fine-tuned on the "
           rf"questions of the same 10 pairs and reads images of the window ({SIM_VLM[0]} on top, {name(dvlm)} at the bottom). Both use "
           r"the first draw of the pairs. Each grade is the mean of two judges, out of 10. Over all test questions, ours scores "
           + f"{ours_s:.1f} against {vlm_s:.1f}" r" for the best fine-tuned VLM on the system, and "
           + f"{ours_d:.1f} against {vlm_d:.1f}" r" on the dynamics (means over three draws of the pairs; \cref{tab:openqa}; "
           r"\texttt{paper/tables\_tex.py reasoning\_examples}). We observe that "
           rf"\emph{{ours gets a higher grade than the VLM on {higher} of these {len(grades)} questions, and "
           + ("never a lower one" if lower == 0 else f"a lower one on {lower}") + r"}.}" "\n"
           r"\label{fig:reasoning_examples}" "\n" r"\end{figure*}" "\n")
    open("paper/reasoning_examples.tex", "w").write(tex)


if __name__ == "__main__":
    import sys

    failed = []
    for f in sys.argv[1:] or ["noinput_floors", "pvs", "views_main", "reasoning", "openqa", "reasoning_examples"]:
        try:
            globals()[f]()
        except Exception as e:  # a missing input stops that table only
            failed.append(f)
            print(f"{f} FAILED: {type(e).__name__}: {e}", flush=True)
    sys.exit(f"failed: {' '.join(failed)}" if failed else 0)
