"""Gallery of test inputs (fig:gallery_main): per domain, our caption and the best VLM's of one random input, and
the top-3 inputs retrieved for a random text query. Draws never look at whether an answer is right.

    python -m paper.gallery           # paper/figs/gallery_main.pdf and runs/gallery/examples.json
    python -m paper.gallery cached    # the figure from runs/gallery/examples.json
"""

import json
import os
import sys
import unicodedata
import zlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from paper.figures import PURPLE
from platonic.labels import item_label, labeler
from prh import plots

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "runs/gallery"
#: tab -> (domain folder, row title)
DOMAINS = {
    "eeg": ("eeg", "Sleep EEG"),
    "wearable": ("wearable", "Wrist motion"),
    "physics": ("physics", "Physical simulations"),
    "lungsound": ("lungsound", "Lung sounds"),
}


def examples(k=100, seed=0):
    """Per domain: the caption example, the retrieval query and its top-3."""
    import torch
    import torch.nn.functional as F

    from platonic import domain
    from platonic import levels as bundle
    from scripts import retrieval_ours as ro
    from prh import features
    from platonic import reports

    ret = json.loads((ROOT / "runs/domains/retrieval_ours.json").read_text())
    out = {}
    for tab, (dom, _) in DOMAINS.items():
        rng, label = np.random.default_rng([seed, zlib.crc32(tab.encode())]), labeler(tab)
        lv = next(x for x in bundle.choose_levels(tab, dom)[0] if x["pairs"] == k)
        caps = json.loads((ROOT / "runs/domains" / dom / f"captions-{lv['tag']}.json").read_text())
        rows = domain.pairs(dom)
        t = rows[rows.test.to_numpy()].reset_index(drop=True)
        assert [Path(c["path"]).name for c in caps] == [Path(p).name for p in t.path], f"{tab}: captions and test rows differ"
        # random test inputs whose reference names a label
        ok = np.array([i for i, c in enumerate(caps) if item_label(tab, label, c["refs"])])
        i = int(rng.choice(ok))
        j = int(rng.choice(ok[ok != i]))
        c = caps[i]
        truth, said = item_label(tab, label, c["refs"]), label(c["pred"])
        # retrieval as in scripts/retrieval_ours.py
        model, td = ro.jepa(tab)
        pick = ret[tab]["curve"][str(k)]
        z, mu = ro.mapped(dom, model, pick["mapping"], td)
        test = torch.tensor(rows.test.to_numpy())
        firsts = [str(x[0]) for x in t.captions]
        zz = F.normalize(z[test] - mu, dim=1)
        tt = F.normalize(features.embed_texts(model, firsts).float() - mu, dim=1)
        r10 = reports.retrieval_scores(zz @ tt.T, firsts)["t2i@10"]
        if abs(r10 - pick["test"]["t2i@10"]) > 1e-3:
            print(f"WARNING {tab}: test t2i@10 {r10:.3f}, retrieval_ours.json {pick['test']['t2i@10']:.3f}", flush=True)
        top = (zz @ tt[j]).topk(3).indices.tolist()
        want = item_label(tab, label, t.captions[j])
        got = [item_label(tab, label, t.captions[n]) for n in top]
        out[tab] = {"level": {kk: lv[kk] for kk in ("tag", "method", "fitted_on", "test")}, "n_test": len(t),
                    "caption": {"row": i, "path": t.path[i], "ref": str(c["refs"][0]), "pred": c["pred"],
                                "label": _show(truth), "said": _show(said), "hit": said == truth},
                    "retrieval": {"map": pick["mapping"], "family": pick["family"], "t2i@10": r10, "row": j, "query": firsts[j],
                                  "label": _show(want), "top": [{"row": n, "path": t.path[n], "ref": firsts[n], "label": _show(g),
                                                                 "hit": g == want, "is_query": n == j} for n, g in zip(top, got)]}}  # fmt: skip
        print(tab, json.dumps(out[tab], indent=1, default=str)[:2500], flush=True)
    return out


def _show(x):
    return sorted(x) if isinstance(x, frozenset) else list(x) if isinstance(x, tuple) else x


VLM_NAMES = {"qwen3.8-27b": "Qwen3.8-27B", "gemma-4-31b": "Gemma-4-31B", "qwen3-omni-30b": "Qwen3-Omni-30B",
             "gemma-4-12b": "Gemma-4-12B", "qwen2.5-vl-7b": "Qwen2.5-VL-7B"}  # fmt: skip


def _key(tab, path):
    """An input's key across renderings: its file name."""
    return Path(path).stem


def vlm_rows(tab, k=100):
    """(model, curve value, test file, {input key: row}) of the best VLM at ``k`` pairs."""
    from paper.figures import VS

    curves = json.loads((ROOT / "runs/domains/curves.json").read_text())[tab]["vlm"]
    model = max((m for m in curves if m in VS and curves[m].get(str(k)) is not None), key=lambda m: curves[m][str(k)])
    choice = json.loads((ROOT / "runs/domains" / curves[model]["rendering"] / "vlm_choice-tuned.json").read_text())
    f = ROOT / choice[model][str(k)]["test"]
    rows = json.loads(f.read_text())
    return model, curves[model][str(k)], f, {_key(tab, r["path"]): r for r in rows}


def extras(ex, k=100):
    """Add the VLM's caption of the same test input to each domain of ``ex``."""
    from scripts import robustness

    for tab, e in ex.items():
        model, curve, f, rows = vlm_rows(tab, k)
        r = rows[_key(tab, e["caption"]["path"])]
        assert " ".join(str(r["refs"][0]).split()) == " ".join(e["caption"]["ref"].split()), f"{tab}: VLM row misaligned"
        assert len(rows) == e["n_test"], f"{tab}: {len(rows)} VLM rows for {e['n_test']} test inputs"
        score = next(iter(robustness.Metric(tab, list(rows.values()))().values()))
        e["vlm"] = {"model": model, "name": VLM_NAMES[model], "file": str(f.relative_to(ROOT)), "curve": curve, "rescored": score,
                    "pred": r["pred"]}  # fmt: skip
        print(tab, e["vlm"], flush=True)
    return ex


TW, TH = 0.72, 0.56  # thumbnail size, inches


def _crop(a, aspect):
    """Centred crop of an image array to width / height = ``aspect``."""
    h, w = a.shape[:2]
    if w / h > aspect:
        c = int(round(h * aspect))
        return a[:, (w - c) // 2 : (w - c) // 2 + c]
    c = int(round(w / aspect))
    return a[(h - c) // 2 : (h - c) // 2 + c]


def draw(ax, tab, path):
    """Draw one input as a thumbnail."""
    path = Path(path)
    ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
    for s in ax.spines.values():
        s.set_linewidth(0.4), s.set_color("0.55")
    if tab == "eeg":  # six channels, one scale
        x = np.load(path).astype(float)[:6]
        x -= np.median(x, 1, keepdims=True)
        s = np.percentile(np.abs(x), 99) + 1e-6
        for r, v in enumerate(x):
            ax.plot(np.arange(len(v)) / 200, (5 - r) - 0.45 * np.clip(v / s, -1.5, 1.5), color="black", lw=0.2)
        ax.set_xlim(0, x.shape[1] / 200), ax.set_ylim(-0.9, 5.9)
    elif tab == "wearable":  # x, y, z accelerations (g)
        x = np.load(path).astype(float)
        for r, (v, c) in enumerate(zip(x, (plots.BLUE, plots.ORANGE, plots.GREEN))):
            ax.plot(np.arange(len(v)) / 30, 4.0 * (2 - r) + np.clip(v, -2, 2), color=c, lw=0.35)
        ax.set_xlim(0, x.shape[1] / 30), ax.set_ylim(-2.3, 10.3)
    elif tab == "physics":  # first field at the last snapshot, as the VLMs see it
        from scripts.physics_images import channels, colours

        x, _ = channels(path)
        cmap, lo, hi = colours(x[..., 0])
        ax.imshow(_crop(x[-1, :, :, 0].T[::-1], TW / TH), cmap=cmap, vmin=lo, vmax=hi, aspect="auto", interpolation="antialiased")
    else:  # lung sounds: spectrogram up to 1 kHz
        from scipy.io import wavfile
        from scipy.signal import spectrogram

        rate, w = wavfile.read(path)
        f, _, s = spectrogram(w[: 5 * rate].astype("float32"), rate, nperseg=512, noverlap=384)
        db = 10 * np.log10(s[f <= 1000] + 1e-10)
        lo, hi = np.percentile(db, [20, 99.5])
        ax.imshow(np.clip((db - lo) / (hi - lo), 0, 1), cmap="magma", origin="lower", aspect="auto", interpolation="antialiased")


_SUP = dict(zip("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+"))
_SYM = {"×": r"$\times$", "−": "-", "≈": r"$\approx$", "–": "--", "—": "---", "‘": "`", "’": "'", "“": "``", "”": "''",
        "≤": r"$\leq$", "≥": r"$\geq$", "°": r"$^\circ$", "µ": r"$\mu$", "±": r"$\pm$", "→": r"$\to$", "…": "..."}  # fmt: skip


def _tex(line):
    """A line of free text for usetex."""
    out = []
    for ch in plots.tex(line):
        name = unicodedata.name(ch, "")
        if ord(ch) < 128:
            out.append(ch)
        elif ch in _SYM:
            out.append(_SYM[ch])
        elif ch in _SUP:
            out.append(f"$^{{{_SUP[ch]}}}$")
        elif name.startswith("GREEK SMALL LETTER") and name.split()[-1] not in ("OMICRON", "SIGMA"):
            out.append(rf"$\{name.split()[-1].lower()}$")
        elif name.startswith("GREEK CAPITAL LETTER"):
            out.append(rf"$\{name.split()[-1].capitalize()}$")
        else:
            out.append(unicodedata.normalize("NFKD", ch).encode("ascii", "ignore").decode())
    return "".join(out)


GOOD, PART, BAD, MUTED = plots.GREEN, "#c4a000", plots.RED, plots.MUTED
CHECK, CROSS = r"$\checkmark$", r"$\boldsymbol{\times}$"
STAGES = {"W": "Wake", "N1": "N1", "N2": "N2", "N3": "N3", "R": "REM"}
PARAMS = {"alpha": "α", "zeta": "ζ", "Rayleigh": "Ra", "Prandtl": "Pr", "Reynolds": "Re", "Schmidt": "Sc", "tcool": "cooling time",
          "gamma": "γ", "boundary": "boundary", "pattern": "pattern", "state": "state"}  # fmt: skip


def _mark(ok):
    return (CHECK if ok else CROSS, GOOD if ok else BAD, True)


def _sets(tab, e, t):
    """The findings a lung-sound report states."""
    from platonic.modalities import lungsound

    return sorted(lungsound.findings(t))


def verdict(tab, text, ref, e):
    """Runs [(text, color, is mark)] marking ``text`` as scored against ``ref``, and whether it is right."""
    label = labeler(tab)
    runs = [(text, None, False), ("→", MUTED, False)]
    if tab in ("eeg", "wearable"):
        w, g = label(ref), label(text)
        name = (STAGES.get(g, g) if tab == "eeg" else g) or "none named"
        return runs + [(name, MUTED, False), _mark(g == w)], g == w
    if tab == "physics":
        from platonic.modalities import physics

        g, w = physics.parse(text), physics.parse(ref)
        oks = [g[q] is not None and g[q] == w[q] for q in physics.SYSTEMS[w["system"]][0]]
        runs += [("system", MUTED, False), _mark(g["system"] == w["system"])]
        for q, ok in zip(physics.SYSTEMS[w["system"]][0], oks):
            runs += [(PARAMS[q], MUTED, False), _mark(ok)]
        return runs, g["system"] == w["system"] and all(oks)
    got, want = _sets(tab, e, text), _sets(tab, e, ref)
    for x in got:
        runs += [(x, MUTED, False), _mark(x in want)]
    missed = [x for x in want if x not in got]
    if missed or not got:
        runs.append((("missed: " + ", ".join(missed)) if missed else "none named", MUTED, False))
    return runs, set(got) == set(want)


def reads(tab, ref, e):
    """Runs showing what the metric reads in a reference, when not plain."""
    if tab == "wearable":
        return [("→ " + str(labeler(tab)(ref)), MUTED, False)]
    if tab == "lungsound":
        return [("→ " + (", ".join(_sets(tab, e, ref)) or "no finding"), MUTED, False)]
    return []


def match(tab, text, query, e):
    """(label, color) of a retrieved input's reference against the query."""
    label = labeler(tab)
    lvl = lambda k, n: GOOD if k == n else PART if k else BAD  # noqa: E731
    if tab == "lungsound":
        want, got = set(_sets(tab, e, query)), set(_sets(tab, e, text))
        return f"{len(want & got)}/{len(want)} findings", lvl(len(want & got), len(want))
    if tab in ("eeg", "wearable"):
        g = label(text)
        return STAGES.get(g, g) if tab == "eeg" else g, GOOD if g == label(query) else BAD
    if tab == "physics":
        from platonic.modalities import physics

        g, w = physics.parse(text), physics.parse(query)
        if g["system"] != w["system"]:
            return "other system", BAD
        oks = [g[q] == w[q] for q in physics.SYSTEMS[w["system"]][0]]
        marks = " ".join(f"{_tex(PARAMS[q])} {CHECK if ok else CROSS}" for q, ok in zip(physics.SYSTEMS[w["system"]][0], oks))
    return marks, lvl(sum(oks) + 1, len(oks) + 1)  # system right: score its parameters


#: Computer Modern widths (em)
_EM = dict(zip("abcdefghijklmnopqrstuvwxyz.,;:'()-/ ", [.5, .556, .444, .556, .444, .306, .5, .556, .278, .306, .528, .278, .833, .556, .5,
                                                        .556, .528, .392, .394, .389, .556, .528, .722, .528, .528, .444, .278, .278, .278,
                                                        .278, .278, .389, .389, .333, .5, .333]))  # fmt: skip


def _inches(word, fs=7):
    """Printed width of a word at ``fs`` points (cmr7 is 1.18 times wider per em than cmr10)."""
    em = 0.78 if word.startswith("$") else sum(_EM.get(ch, 0.72 if ch.isupper() else 0.5) for ch in word)
    return em * fs / 72 * 1.18


def layout(runs, width, lines):
    """Wrap runs to ``width`` inches in at most ``lines`` lines, cutting the longest run in the middle if needed."""

    def wrap(runs):
        size = lambda line: sum(_inches(w) for w, _, _ in line) + _inches(" ") * (len(line) - 1)  # noqa: E731
        out, cur = [], []
        for it in [(w, c, m) for t, c, m in runs for w in ([t] if m else str(t).split())]:
            if cur and size(cur + [it]) > width:  # a mark never starts a line, an arrow never ends one
                carry = [cur.pop()] if it[2] and len(cur) > 1 and not cur[-1][2] else []
                carry = ([cur.pop()] if len(cur) > 1 and cur[-1][0] == "→" else []) + carry
                out, cur = out + [cur], carry
            cur = cur + [it]
        return out + [cur] if cur else out

    out = wrap(runs)
    j = max(range(len(runs)), key=lambda i: 0 if runs[i][2] else len(str(runs[i][0])))
    words = str(runs[j][0]).split()
    for keep in range(len(words) - 1, 0, -1):
        if len(out) <= lines:
            break
        short = " ".join(words[: keep // 2] + ["..."] + words[len(words) - (keep - keep // 2) :])
        out = wrap(runs[:j] + [(short, runs[j][1], False)] + runs[j + 1 :])
    return out


def put(ax, x, y, lines, color, lh, fs=7):
    """Draw :func:`layout`'s lines from baseline ``y`` down."""
    fig = ax.figure
    rend = fig.canvas.get_renderer()
    for i, line in enumerate(lines):
        segs = []
        for w, c, m in line:
            c = c or color
            if segs and not m and not segs[-1][2] and segs[-1][1] == c:
                segs[-1][0] += " " + w
            else:
                segs.append([w, c, m])
        xc = x
        for s, c, m in segs:
            t = ax.text(xc, y - i * lh, s if m else _tex(s), color=c, fontsize=fs, va="baseline")
            xc += t.get_window_extent(rend).width / fig.dpi + 0.032


@plots.styled
def gallery(out="paper/figs/gallery_main.pdf", k=100, seed=0, ex=None, drop=()):
    """Draw the gallery from ``ex`` (computed and cached if None), leaving out the domains in ``drop``."""
    from paper.figures import VS

    os.chdir(ROOT)
    CACHE.mkdir(parents=True, exist_ok=True)
    if ex is None:
        ex = extras(examples(k, seed), k)
        (CACHE / "examples.json").write_text(json.dumps(ex, indent=1, default=str))
    tabs = [t for t in DOMAINS if t in ex and t not in drop]
    FS, LH, GAP, HEAD, PAD, LAB = 7, 0.107, 0.028, 0.16, 0.045, 0.34
    W, top = plots.PAGE, 0.26
    X_TXT = TW + 0.07  # texts
    X_R = W - 3 * TW - 2 * 0.06  # retrieved thumbnails
    X_Q = X_R - 0.07 - 1.05  # query
    WID, QWID = X_Q - 0.07 - X_TXT - LAB, X_R - 0.06 - X_Q
    rows, counts = [], []
    for tab in tabs:  # each row is as tall as its contents
        e = ex[tab]
        c, v, q = e["caption"], e["vlm"], e["retrieval"]
        ours, ours_ok = verdict(tab, c["pred"], c["ref"], e)
        vlm, vlm_ok = verdict(tab, v["pred"], c["ref"], e)
        texts = [layout([(c["ref"], None, False), *reads(tab, c["ref"], e)], WID, 2), layout(ours, WID, 3), layout(vlm, WID, 3)]
        query = layout([(f"``{q['query']}''", None, False)], QWID, 7)
        tops = [match(tab, it["ref"], q["query"], e) for it in q["top"]]
        content = max(sum(map(len, texts)) * LH + 2 * GAP + 0.02, len(query) * LH + 0.02, TH + 0.15)
        rows.append((tab, e, texts, query, tops, HEAD + content + PAD))
        counts.append({"tab": tab, "ours": ours_ok, "vlm": vlm_ok, "top": [lab for lab, _ in tops],
                       "full": sum(col == GOOD for _, col in tops), "part": sum(col == PART for _, col in tops)})  # fmt: skip
    H = top + sum(r[-1] for r in rows)
    fig = plt.figure(figsize=(W, H), layout="none")
    bg = fig.add_axes([0, 0, 1, 1])
    bg.set_xlim(0, W), bg.set_ylim(0, H), bg.axis("off")
    box = lambda x, y, w, h: fig.add_axes([x / W, y / H, w / W, h / H])  # noqa: E731
    y = H - 0.04
    bg.text(0, y, r"\textbf{Test input}", fontsize=8, va="top")
    bg.text(X_TXT, y, rf"\textbf{{Reference, ours, best VLM ({k} pairs)}}", fontsize=8, va="top")
    bg.text(X_Q, y, r"\textbf{Text query}", fontsize=8, va="top")
    bg.text(X_R, y, r"\textbf{Top-3 test inputs retrieved for it}", fontsize=8, va="top")
    y0 = H - top
    for tab, e, texts, query, tops, h in rows:
        v = e["vlm"]
        bg.plot([0, W], [y0, y0], color="0.8", lw=0.5)
        bg.text(0, y0 - 0.13, rf"\textbf{{{DOMAINS[tab][1]}}}", fontsize=8, va="baseline")
        bg.text(W, y0 - 0.13, f"VLM: {v['name']}, fine-tuned on the same {k} pairs; retrieval among {e['n_test']:,} test inputs",
                fontsize=FS, va="baseline", ha="right", color=MUTED)
        yt = y0 - HEAD - TH
        draw(box(0, yt, TW, TH), tab, e["caption"]["path"])
        yb = y0 - HEAD - 0.08
        for (lab, col, style), lines in zip(((r"\textit{Ref.}", MUTED, None), (r"\textbf{Ours}", PURPLE, PURPLE),
                                            (r"\textbf{VLM}", VS[v["model"]][0], VS[v["model"]][0])), texts):  # fmt: skip
            bg.text(X_TXT, yb, lab, fontsize=FS, va="baseline", color=col)
            put(bg, X_TXT + LAB, yb, lines, style or "black", LH)
            yb -= len(lines) * LH + GAP
        put(bg, X_Q, y0 - HEAD - 0.08, query, "black", LH)
        for n, (it, (lab, col)) in enumerate(zip(e["retrieval"]["top"], tops)):
            x = X_R + n * (TW + 0.06)
            ax = box(x, yt, TW, TH)
            draw(ax, tab, it["path"])
            for sp in ax.spines.values():
                sp.set_color(col), sp.set_linewidth(1.1)
            bg.text(x + TW / 2, yt - 0.11, lab if "$" in lab else _tex(lab), fontsize=FS, ha="center", va="baseline", color=col)
        y0 -= h
    for c in counts:
        print(c)
    print(f"height {H:.2f} in; ours all right {sum(c['ours'] for c in counts)}/{len(counts)}, VLM {sum(c['vlm'] for c in counts)}/{len(counts)}; "
          f"retrieved: full {sum(c['full'] for c in counts)}, part {sum(c['part'] for c in counts)} of {3 * len(counts)}")  # fmt: skip
    fig.savefig(out)
    return counts


if __name__ == "__main__":
    os.chdir(ROOT)
    f = CACHE / "examples.json"
    gallery(ex=json.loads(f.read_text()) if len(sys.argv) > 1 and sys.argv[1] == "cached" and f.exists() else None)
