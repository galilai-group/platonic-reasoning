"""The public API on a synthetic reasoner folder (base install; the torch reference needs torch)."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest

import platonic_reasoning as pr
from platonic_reasoning.reasoner import _normalize

DA, DT, K, N = 12, 6, 8, 40  # anchor width, text width, pairs, corpus size


def _reasoner(tmp_path, seed=0):
    """A packed reasoner folder with random maps and ``N`` corpus texts, two with equal directions."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from safetensors.numpy import save_file

    g = np.random.default_rng(seed)
    (tmp_path / "maps").mkdir()
    (tmp_path / "corpus").mkdir()
    mu_a, sd_a, mu = g.normal(size=DA), 1 + g.random(DA), g.normal(size=DT)
    save_file({"Zk": g.normal(size=(K, DA)), "E": _normalize(g.normal(size=(K, DT))), "mu_a": mu_a, "sd_a": sd_a, "mu": mu,
               "scale": np.array(2.5)}, str(tmp_path / "maps/ridge-k8.safetensors"))  # fmt: skip
    dirs = _normalize(g.normal(size=(N, DT)))
    dirs[7] = dirs[3]  # an exact tie: the earlier text comes first
    save_file({"directions": dirs, "mean": mu}, str(tmp_path / "corpus/directions.safetensors"))
    pq.write_table(pa.table({"text": [f"description {i}" for i in range(N)]}), tmp_path / "corpus/texts.parquet")
    cfg = {"kind": "reasoner", "domain": "toy", "modality": "toy signal", "anchor": {"repo": "toy/anchor", "layer": -1},
           "text_jepa": {"path": "jepa", "max_length": 64}, "default_pairs": 8,
           "maps": {"8": {"file": "maps/ridge-k8.safetensors", "gamma": 1.0}},
           "corpus": {"texts": "corpus/texts.parquet", "directions": "corpus/directions.safetensors"},
           "prompt": {"context_header": "Candidates, most likely first:", "item": "{rank}. {text}",
                      "question": "Question about this {modality}: {question}\n{instruction}", "instruction": "Answer briefly.",
                      "n_hypotheses": 5},
           "reasoner": {"model": "toy/llm", "system": "Reasoning: low", "temperature": 0, "max_tokens": 64}}  # fmt: skip
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    return tmp_path, g


def test_hypotheses_match_a_slow_reference(tmp_path):
    folder, g = _reasoner(tmp_path)
    r = pr.from_pretrained(str(folder))
    assert isinstance(r, pr.PlatonicReasoner) and r.pairs == [8]
    a = g.normal(size=(5, DA)).astype(np.float32)
    got = r.hypotheses(a)
    m, c = r.maps[8], r.corpus
    for row, h in zip(a.astype(np.float64), got):  # one input at a time, in plain loops
        z = (row - m.mu_a) / m.sd_a
        K_ = m.Zk @ m.Zk.T / DA
        w = np.linalg.solve(K_ + np.trace(K_) / K * np.eye(K), m.E)
        pred = (z @ m.Zk.T / DA) @ w
        y = m.mu + pred / np.linalg.norm(pred) * m.scale - c["mean"]
        cos = [float(y @ d / np.linalg.norm(y)) for d in c["dirs"]]
        order = sorted(range(N), key=lambda i: (-cos[i], i))[:5]
        assert [t for t, _ in h] == [c["texts"][i] for i in order]
        assert np.allclose([s for _, s in h], [cos[i] for i in order], atol=1e-12)
    one = r.hypotheses(a[2])  # one input: one list
    assert [t for t, _ in one] == [t for t, _ in got[2]] and np.allclose([s for _, s in one], [s for _, s in got[2]], atol=1e-12)
    assert [t for t, _ in r.hypotheses(a, n=3)[0]] == [t for t, _ in got[0][:3]]


def test_ties_keep_the_earlier_text(tmp_path):
    folder, _ = _reasoner(tmp_path)
    r = pr.PlatonicReasoner(folder)
    m, c = r.maps[8], r.corpus
    # a query mapped exactly onto the tied direction of texts 3 and 7
    target = c["dirs"][3]
    Kz = m.Zk @ m.Zk.T / DA
    M = m.Zk.T / DA @ np.linalg.solve(Kz + np.trace(Kz) / K * np.eye(K), m.E)  # standardized features -> prediction
    z = np.linalg.lstsq(M.T, target, rcond=None)[0]
    h = r.hypotheses(z * m.sd_a + m.mu_a, n=2)
    assert [t for t, _ in h] == ["description 3", "description 7"]


def test_matches_the_torch_reference(tmp_path):
    torch = pytest.importorskip("torch")
    F = torch.nn.functional
    folder, g = _reasoner(tmp_path)
    r = pr.PlatonicReasoner(folder)
    m, c = r.maps[8], r.corpus
    a = torch.tensor(g.normal(size=(7, DA)), dtype=torch.float32)
    Zk, E = torch.from_numpy(m.Zk), torch.from_numpy(m.E)
    Kt = Zk @ Zk.T / DA
    pred = ((a.double() - torch.from_numpy(m.mu_a)) / torch.from_numpy(m.sd_a)) @ Zk.T / DA @ torch.linalg.solve(
        Kt + torch.trace(Kt) / K * torch.eye(K, dtype=Kt.dtype), E)  # fmt: skip
    z = F.normalize(torch.from_numpy(m.mu) + F.normalize(pred, dim=1) * float(m.scale) - torch.from_numpy(c["mean"]), dim=1)
    sim, idx = (z @ torch.from_numpy(c["dirs"]).T).topk(5, dim=1)
    got = r.hypotheses(a)  # a torch tensor in, like cached features
    for g_, ix, sx in zip(got, idx.tolist(), sim.tolist()):
        assert [t for t, _ in g_] == [c["texts"][i] for i in ix]
        assert max(abs(s - t) for (_, s), t in zip(g_, sx)) < 1e-12


def test_prompt_messages_and_ask(tmp_path):
    folder, g = _reasoner(tmp_path)
    r = pr.PlatonicReasoner(folder)
    h = [("first text", 0.9), ("second text", 0.8)]
    assert r.prompt("What is it?", h) == ("Candidates, most likely first:\n1. first text\n2. second text\n"
                                          "Question about this toy signal: What is it?\nAnswer briefly.")  # fmt: skip
    seen = {}

    def client(messages, **params):
        seen.update(messages=messages, params=params)
        return "an answer"

    assert r.ask("What is it?", hypotheses=h, client=client) == "an answer"
    assert seen["messages"] == [{"role": "system", "content": "Reasoning: low"}, {"role": "user", "content": r.prompt("What is it?", h)}]
    assert seen["params"] == {"temperature": 0, "max_tokens": 64}
    r.ask("What is it?", g.normal(size=DA), client=client, max_tokens=8)  # from features, a setting overridden
    assert seen["params"]["max_tokens"] == 8 and seen["messages"][1]["content"].count("\n") == 5 + 2


def test_openai_chat_request():
    got = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            got.update(path=self.path, auth=self.headers.get("Authorization"),
                       body=json.loads(self.rfile.read(int(self.headers["Content-Length"]))))  # fmt: skip
            out = json.dumps({"choices": [{"message": {"content": "  hello  "}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.handle_request, daemon=True).start()
    chat = pr.OpenAIChat(model="m", base_url=f"http://127.0.0.1:{server.server_port}/v1/", api_key="k", temperature=0)
    assert chat([{"role": "user", "content": "hi"}], max_tokens=3) == "hello"
    server.server_close()
    assert got["path"] == "/v1/chat/completions" and got["auth"] == "Bearer k"
    assert got["body"] == {"model": "m", "messages": [{"role": "user", "content": "hi"}], "temperature": 0, "max_tokens": 3}


def test_kind_of_each_layout(tmp_path):
    (tmp_path / "reasoner").mkdir()
    folder, _ = _reasoner(tmp_path / "reasoner")
    assert pr.kind(folder) == "reasoner"
    cfg = json.loads((folder / "config.json").read_text())
    del cfg["kind"]
    (folder / "config.json").write_text(json.dumps(cfg))
    assert pr.kind(folder) == "reasoner"  # no "kind" field: inferred from the layout
    layouts = {"captioner": {"config.json": {"anchor": "x", "levels": [], "decoder": "decoder"}},
               "decoder": {"decoder-k10/config.json": {"lm": "lm"}, "decoder-k100/config.json": {"lm": "lm"}},
               "jepa": {"config.json": {"model_type": "bert", "platonic_jepa": {"max_length": 64}}}}  # fmt: skip
    for kind, files in layouts.items():
        for f, content in files.items():
            (tmp_path / kind / f).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / kind / f).write_text(json.dumps(content))
        assert pr.kind(tmp_path / kind) == kind
    dec = pr.PlatonicDecoder(tmp_path / "decoder")
    assert dec.decoders == {10: "decoder-k10", 100: "decoder-k100"}
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError):
        pr.kind(tmp_path / "empty")


def test_jepa_and_reasoner_embed_empty_and_device(tmp_path):
    import types

    torch = pytest.importorskip("torch")

    class TinyEncoder(torch.nn.Module):
        def __init__(self, width=4):
            super().__init__()
            self.proj = torch.nn.Linear(4, width)
            self.config = types.SimpleNamespace(hidden_size=width)

        def forward(self, input_ids):
            assert input_ids.device == self.proj.weight.device
            h = self.proj(input_ids.float()).unsqueeze(1)
            return types.SimpleNamespace(last_hidden_state=h)

    def tok(texts, **kw):
        return {"input_ids": torch.ones((len(texts), 4), dtype=torch.long)}

    jepa = object.__new__(pr.PlatonicJEPA)
    jepa.max_length, jepa.tok, jepa.net, jepa.mean = 8, tok, TinyEncoder(4), torch.zeros(4)
    assert tuple(jepa.embed([]).shape) == (0, 4)
    out = jepa.embed(["hello", "world"], center=True)
    assert tuple(out.shape) == (2, 4) and out.device.type == "cpu"

    if torch.cuda.is_available():
        jepa.net = jepa.net.to("cuda")
        out_gpu = jepa.embed(["hello"], center=True)
        assert tuple(out_gpu.shape) == (1, 4) and out_gpu.device.type == "cpu"

    folder, _ = _reasoner(tmp_path)
    r = pr.PlatonicReasoner(folder)
    r.__dict__["_jepa"] = (tok, TinyEncoder(6))
    assert tuple(r.embed_texts([]).shape) == (0, 6)
    out_r = r.embed_texts("single text")
    assert tuple(out_r.shape) == (1, 6) and out_r.device.type == "cpu"
