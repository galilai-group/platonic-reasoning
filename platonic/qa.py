"""Open-ended question answering graded by two language-model judges (scripts/openqa.py, scripts/dynqa.py).

A method is a list of answers, one per question; :func:`write_judging` writes the judging chats, :func:`judged`
reads the grades and :func:`summary` makes a table row."""

import json
import re

import numpy as np

JUDGES = ("gptoss", "qwen38")
JUDGE = """You grade an AI assistant's answer to a question about a {m}, against an expert reference answer.
Question: {q}
Reference answer: {r}
Assistant's answer: {c}
Score the assistant's answer from 0 to 10 for factual agreement with the reference: 10 = states the same facts, 5 = partly right or vague, 0 = wrong, empty or unrelated. Ignore style and length; do not reward claims beyond the reference unless they are standard consequences of it.
Reply with the integer score only."""


def parse(out):
    """[(question, answer)] x 5 from a Q1/A1 ... Q5/A5 reply, or [] when it does not parse."""
    qa = []
    for i in range(1, 6):
        q = re.search(rf"Q{i}:\s*(.+?)\s*(?=A{i}:)", out, re.S)
        a = re.search(rf"A{i}:\s*(.+?)\s*(?=Q{i + 1}:|$)", out, re.S)
        if not (q and a):
            return []
        qa.append((" ".join(q.group(1).split()), " ".join(a.group(1).split())))
    return qa


def score(s):
    """A judge's grade: the first integer of its reply, at most 10; NaN when it has none."""
    m = re.search(r"\d+", str(s))
    return min(10, int(m.group())) if m else np.nan


def draw_base(meth):
    """The method a draw belongs to and the draw; (None, None) for a single-draw method. Draw d >= 100 (pairs chosen from
    the anchor, scripts/select_pairs.py) is draw d - 100 of ``<method>-sel``."""
    if m := re.fullmatch(r"(vlm-.+)-m(\d+)(-k\d+)-e\d+-ft", meth):
        b, d = f"{m[1]}{m[3]}-ft-matched", int(m[2])
    elif m := re.fullmatch(r"(.+-k\d+)-d(\d+)", meth) or re.fullmatch(r"(llm-[a-z0-9]+@[a-z0-9]+-k\d+)(?:d(\d+))?", meth):
        b, d = m[1], int(m[2] or 0)
    else:
        return None, None
    return (f"{b}-sel", d - 100) if d >= 100 else (b, d)


def pair_questions(folder, chats):
    """Questions and answers gpt-oss wrote for the pairs of ``chats``; unanswered chats go to a new round file."""
    old, outs = (json.loads((folder / f).read_text()) for f in ("gen-pairs.json", "gen-pairs-out.json"))
    assert all(old[p] == c for p, c in chats.items() if p < len(old)), "not the chats gen-pairs.json was written with"
    got, new = {p: outs[p] for p in chats if p < len(old)}, sorted(p for p in chats if p >= len(old))
    rounds = sorted(folder.glob("gen-pairs-m*-meta.json"), key=lambda f: int(f.name[11:-10] or 1))  # m, m2, m3, ...
    pending = []
    for meta in rounds:
        out = folder / meta.name.replace("-meta.json", "-out.json")
        if out.exists():
            got |= dict(zip(json.loads(meta.read_text()), json.loads(out.read_text())))
        else:
            pending.append(out.name)
    if miss := [p for p in new if p not in got]:
        if pending:
            print(f"{folder}: positions {miss} wait for {pending}", flush=True)
        else:  # a new round for the missing positions
            tag = "m" if not rounds else f"m{len(rounds) + 1}"
            (folder / f"gen-pairs-{tag}.json").write_text(json.dumps([chats[p] for p in miss]))
            (folder / f"gen-pairs-{tag}-meta.json").write_text(json.dumps(miss))
            print(f"{folder}: {len(miss)} pair chats to answer -> gen-pairs-{tag}.json", flush=True)
    qa = {p: parse(x) for p, x in got.items() if p in chats}
    assert all(qa.values()), f"{folder}: unparsed answers for positions {[p for p, x in qa.items() if not x]}"
    return qa


def answer_files(folder, q, vlm_folder):
    """``{method: answers}`` of the decoder maps, the text readers and the VLMs."""
    out = {}
    for f in sorted(folder.glob("ours-*-k*-d*.json")):
        name, rest = f.stem[5:].rsplit("-k", 1)
        for tag, v in json.loads(f.read_text()).items():
            if isinstance(v, dict) and "preds" in v:
                out[f"{name}-{tag}-k{rest}"] = v["preds"]  # no ':' in file names
    for f in sorted(folder.glob("answers-*-k*.json")):
        out[f"llm-{f.stem[8:]}"] = json.loads(f.read_text())
    for f in sorted(vlm_folder.glob("vlm-*.json")):
        g = {x["uid"]: x["pred"] for x in json.loads(f.read_text())}
        miss = [u for u, sp in zip(q.uid, q.split) if sp == "test" and u not in g]
        assert not miss, f"{f.name}: {len(miss)} test questions have no answer"
        out[f.stem] = [g.get(u, "") for u in q.uid]  # VLMs answer test questions only
    return out


def write_judging(jd, answers, q, m):
    """The judging chats (``jd/<method>.json``) of every method of ``answers`` not judged yet; returns how many."""
    jd.mkdir(parents=True, exist_ok=True)
    n = 0
    for meth, preds in answers.items():
        f = jd / f"{meth}.json"
        if f.exists() or any((jd / f"{meth}@{j}.json").exists() for j in JUDGES):
            continue
        f.write_text(json.dumps([[{"role": "user", "content": JUDGE.format(m=m, q=x, r=r, c=c or "(no answer)")}]
                                 for x, r, c in zip(q.question, q.reference, preds)]))  # fmt: skip
        n += 1
    return n


def judged(jd, test):
    """Per-question grades of each judged method (mean of judges, and per judge), plus ``<base>-draws`` means."""
    means, judges = {}, {}
    for meth in sorted({f.stem.rsplit("@", 1)[0] for f in jd.glob("*@*.json")}) if jd.exists() else []:
        sc = {j: np.array([score(x) for x in json.loads((jd / f"{meth}@{j}.json").read_text())], float)
              for j in JUDGES if (jd / f"{meth}@{j}.json").exists()}  # fmt: skip
        if sc:  # a chat file whose method has an '@' splits into a name with no judged file
            if meth.startswith("vlm-"):
                sc = {j: np.where(test, v, np.nan) for j, v in sc.items()}
            means[meth], judges[meth] = np.nanmean(np.stack(list(sc.values())), 0), sc
    groups = {}
    for meth in means:
        base, draw = draw_base(meth)
        if base is not None and len(judges[meth]) == 2:
            groups.setdefault(base, {})[draw] = meth
    for base, g in groups.items():
        if sorted(g) == [0, 1, 2]:
            means[f"{base}-draws"] = np.nanmean(np.stack([means[g[x]] for x in (0, 1, 2)]), 0)
            judges[f"{base}-draws"] = {j: np.nanmean(np.stack([judges[g[x]][j] for x in (0, 1, 2)]), 0) for j in JUDGES}
    return means, judges


def bootstrap(values, clusters, n=1000, seed=0):
    """95% bootstrap interval (0-100) of the mean of ``values``, resampling clusters; NaN grades left out."""
    u, inv = np.unique(clusters, return_inverse=True)
    ok = ~np.isnan(values)
    s, c = np.bincount(inv, weights=np.where(ok, values, 0)), np.bincount(inv, weights=ok)
    rng = np.random.default_rng(seed)
    boot = [s[i].sum() / c[i].sum() * 10 for i in (rng.integers(0, len(u), len(u)) for _ in range(n))]
    return np.percentile(boot, 2.5), np.percentile(boot, 97.5)


def summary(mean, sc, test, clusters, extra=()):
    """A method's table row: val, test, per-judge test, ``extra``, judge correlation and test interval."""
    r = {"val": np.nanmean(mean[~test]) * 10, "test": np.nanmean(mean[test]) * 10,
         **{f"test_{j}": np.nanmean(v[test]) * 10 for j, v in sc.items()}, **dict(extra)}  # fmt: skip
    if len(sc) == 2:
        a, b = (v[test] for v in sc.values())
        ok = ~np.isnan(a) & ~np.isnan(b)
        r["judge_corr"] = float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 2 else np.nan
    lo, hi = bootstrap(mean[test], clusters)
    return r | {"test_lo": lo, "test_hi": hi}
