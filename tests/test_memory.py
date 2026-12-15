"""Tests for EpisodicMemory (base install, no torch required)."""

import types

import numpy as np
import pytest

import platonic_reasoning as pr


def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def test_text_only_temporal_ordering_and_abstention():
    mem = pr.EpisodicMemory()
    mem.add("Run 1 initially used dt=0.01 on a 128x128 grid.", timestamp="2026-01-10")
    mem.add("Unrelated note about baking sourdough bread at 230C.", timestamp="2026-01-15")
    mem.add("Updated Run 1 to dt=0.005 after stability checks.", timestamp="2026-02-14")

    hits = mem.retrieve("What dt does Run 1 use?", k=5)
    assert len(hits) == 2
    assert [e.timestamp for e, _ in hits] == ["2026-01-10", "2026-02-14"]
    assert "dt=0.005" in hits[-1][0].text

    ranked = mem.retrieve("What dt does Run 1 use?", k=5, chronological=False)
    assert ranked[0][1] >= ranked[1][1]

    # Zero-token abstention for unrelated queries
    assert mem.retrieve("Who won the 1998 world cup?") == []
    assert mem.prompt("Who won the 1998 world cup?") == "Who won the 1998 world cup?"


def test_hybrid_paraphrase_bypass_and_exact_number_disambiguation():
    # Axis 0: dog/beach semantics, Axis 1: physics/solver semantics, Axis 2: cooking semantics
    vocab = {
        "A dog runs along the beach.": [1.0, 0.0, 0.0],
        "Canine sprinting by the ocean": [0.98, 0.05, 0.0],
        "Simulation alpha converged with Re=1200.": [0.0, 0.99, 0.02],
        "Simulation alpha diverged with Re=4800.": [0.0, 0.99, 0.02],
        "What happened to simulation alpha at Re=4800?": [0.0, 0.99, 0.02],
        "Quantum teleportation protocol": [0.05, 0.05, 0.99],
    }

    class FakeJEPA:
        mean = np.array([0.0, 0.0, 0.0])

        def embed(self, texts, center=False):
            return np.stack([_unit(vocab[t]) for t in texts])

    mem = pr.EpisodicMemory(FakeJEPA(), center=False, alpha=0.55, dense_bypass=0.60, min_score=0.25)
    mem.add("A dog runs along the beach.", timestamp="2026-01-01")
    mem.add("Simulation alpha converged with Re=1200.", timestamp="2026-01-02")
    mem.add("Simulation alpha diverged with Re=4800.", timestamp="2026-01-03")

    # Zero lexical overlap, high dense similarity -> passes via dense_bypass
    hits = mem.retrieve("Canine sprinting by the ocean", k=2)
    assert len(hits) == 1 and hits[0][0].text == "A dog runs along the beach."

    # Identical dense vectors, discrete number Re=4800 disambiguated by BM25
    ranked = mem.retrieve("What happened to simulation alpha at Re=4800?", k=2, chronological=False)
    assert ranked[0][0].text == "Simulation alpha diverged with Re=4800."
    assert ranked[0][1] > ranked[1][1]

    # Low dense similarity and zero lexical overlap -> abstains
    assert mem.retrieve("Quantum teleportation protocol") == []


def test_encoder_adapters_and_precomputed_vectors():
    class FakeReasoner:
        def embed_texts(self, texts):
            return np.ones((len(texts), 4), dtype=np.float32)

    mem_r = pr.EpisodicMemory(FakeReasoner(), center=False)
    mem_r.add("Navier-Stokes simulation on channel flow.")
    assert len(mem_r) == 1 and len(mem_r.retrieve("channel flow")) == 1

    mem_fn = pr.EpisodicMemory(lambda texts: np.eye(3, dtype=np.float64)[: len(texts)], center=False)
    mem_fn.add_many(["alpha", "beta"])
    assert len(mem_fn) == 2

    mem_vec = pr.EpisodicMemory(center=False)
    mem_vec.add("Stored with manual vector.", vector=[1.0, 0.0, 0.0], timestamp="2026-03-01")
    hits = mem_vec.retrieve("manual vector", vector=[1.0, 0.0, 0.0])
    assert len(hits) == 1 and hits[0][0].timestamp == "2026-03-01"


def test_save_and_load_roundtrip(tmp_path):
    g = np.random.default_rng(42)
    vecs = g.normal(size=(4, 8))
    mean = g.normal(size=8)
    texts = [
        "Initial target budget is 5000 CHF.",
        "Team moved from Zurich to Basel.",
        "Target budget increased to 7500 CHF.",
        "Team relocated from Basel to Geneva.",
    ]
    timestamps = ["2026-01-01", "2026-01-05", "2026-02-01", "2026-03-10"]

    mem = pr.EpisodicMemory(mean=mean)
    mem.add_many(texts, vectors=vecs, timestamps=timestamps, metadatas=[{"id": i} for i in range(4)])
    q_vec = vecs[2] + 0.05 * g.normal(size=8)
    before = mem.retrieve("What is the current target budget?", vector=q_vec, k=3)

    save_dir = mem.save(tmp_path / "mem_store")
    assert (save_dir / "config.json").exists() and (save_dir / "embeddings.safetensors").exists()

    loaded = pr.EpisodicMemory.load(save_dir)
    after = loaded.retrieve("What is the current target budget?", vector=q_vec, k=3)

    assert len(loaded) == len(mem)
    assert [e for e, _ in after] == [e for e, _ in before]
    assert np.allclose([s for _, s in after], [s for _, s in before], atol=1e-12)
    assert loaded.entries[0].metadata == {"id": 0}


def test_prompt_messages_and_ask():
    mem = pr.EpisodicMemory()
    mem.add("Sensor calibration offset is -0.42 mV.", timestamp="2026-04-01")

    seen = {}

    def client(messages, **params):
        seen.update(messages=messages, params=params)
        return "Offset is -0.42 mV."

    ans = mem.ask("What is the sensor calibration offset?", client=client, system="Be concise.", temperature=0)
    assert ans == "Offset is -0.42 mV."
    assert seen["messages"][0] == {"role": "system", "content": "Be concise."}
    assert "[2026-04-01] Sensor calibration offset is -0.42 mV." in seen["messages"][1]["content"]
    assert "If the memory does not contain the answer" in seen["messages"][1]["content"]
    assert seen["params"] == {"temperature": 0}

    # OpenAI-compatible client duck typing
    class FakeOpenAI:
        class _Completions:
            @staticmethod
            def create(**kw):
                msg = types.SimpleNamespace(content="  -0.42 mV  ")
                return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])

        chat = types.SimpleNamespace(completions=_Completions())

    assert mem.ask("What is the sensor calibration offset?", client=FakeOpenAI(), model="toy") == "-0.42 mV"


def test_validation_and_edge_cases():
    with pytest.raises(ValueError):
        pr.EpisodicMemory(alpha=1.5)

    mem = pr.EpisodicMemory()
    assert mem.retrieve("anything") == []
    assert mem.add_many([]) == []
    assert mem.context([]) == ""

    mem.add("first", vector=[1.0, 0.0])
    with pytest.raises(ValueError):
        mem.add("second")  # missing vector when memory holds vectors
    with pytest.raises(ValueError):
        mem.add("wrong width", vector=[1.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        mem.retrieve("first", vector=[1.0, 0.0, 0.0])

    mem_text = pr.EpisodicMemory()
    mem_text.add("text only")
    with pytest.raises(ValueError):
        mem_text.add("cannot mix", vector=[1.0, 0.0])
