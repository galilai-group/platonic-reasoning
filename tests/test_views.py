"""The certified directions (``platonic.certify``) and the positive lists dataset (``platonic.data``)."""

import torch

from platonic.certify import canonical_correlation, certified_directions
from platonic.data import Lists


def test_certified_directions_find_the_shared_subspace_among_nuisance():
    g = torch.Generator().manual_seed(0)
    n, d = 4000, 12
    world = torch.randn(n, 3, generator=g, dtype=torch.float64)  # shared by both modalities
    mix_t, mix_i = torch.randn(d, d, generator=g, dtype=torch.float64), torch.randn(d, d, generator=g, dtype=torch.float64)
    text = torch.cat([world, torch.randn(n, d - 3, generator=g, dtype=torch.float64)], 1) @ mix_t
    image = torch.cat([world, torch.randn(n, d - 3, generator=g, dtype=torch.float64)], 1) @ mix_i
    _, c = canonical_correlation(text[:1000], image[:1000])
    assert (c[:3] > 0.85).all() and (c[3:] < 0.2).all()
    z = certified_directions(text, text[:1000], image, image[:1000], r=3, k=d)(text)
    fit = torch.linalg.lstsq(z, world).solution  # the 3 certified coordinates span the world, not the nuisance
    assert ((z @ fit - world).pow(2).mean() / world.pow(2).mean()) < 0.01


def test_lists_draw_every_view_from_the_items_list(tmp_path):
    path = tmp_path / "lists.pt"
    torch.save({"texts": ["a dog runs", "a puppy plays", "a red car"], "lists": [[0, 1], [1, 0], [2]]}, path)
    good, bad = Lists(path, q=1.0), Lists(path, q=0.0)
    assert len(good) == 3 and isinstance(good[0][0], list) and len(good[0][0]) == 2
    assert torch.equal(bad[0][0], good[0][0][0])  # the item's own text, alone: bad views


def test_world_swap_keeps_the_certified_coordinates_and_takes_the_donors_nuisance():
    from platonic.certify import world_swap

    g = torch.Generator().manual_seed(1)
    n, d = 3000, 10
    world = torch.randn(n, 2, generator=g, dtype=torch.float64)
    text = torch.cat([world, torch.randn(n, d - 2, generator=g, dtype=torch.float64)], 1)
    image = torch.cat([world, torch.randn(n, 4, generator=g, dtype=torch.float64)], 1)
    swap = world_swap(text, text[:1000], image, image[:1000], r=2, k=d)
    assert torch.allclose(swap(text[:5], text[:5]), text[:5])
    new = swap(text[:500], text[500:1000])
    assert torch.allclose(new[:, :2], text[:500, :2], atol=0.1)  # the world coordinates stay
    assert (new[:, 2:] - text[500:1000, 2:]).abs().mean() < 0.1  # the nuisance is the donor's


def test_wikicombine_joins_rewrites_row_by_row_without_hedges(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from platonic.generate import wikicombine

    a = ["The photograph shows a red bus on a street.", "A photo depicts two brown dogs on grass 在草地上."]
    for prompt, gen in [("a", a), ("b", ["one two three four five", "too short"])]:
        (tmp_path / prompt / "data" / "train_data").mkdir(parents=True)
        table = pa.table({"org_caption": ["s0", "s1"], "alt_gen": gen})
        pq.write_table(table, tmp_path / prompt / "data" / "train_data" / "train-00000.parquet")
    wikicombine("ab", "a", "b", out=tmp_path)
    t = pq.read_table(tmp_path / "ab" / "data" / "train_data" / "train-00000.parquet").to_pydict()
    assert t["alt_gen0"] == ["A red bus on a street.", "Two brown dogs on grass"]  # hedge removed, cut before Chinese
    assert t["org_caption"] == ["s0", "s1"] and t["alt_gen1"] == ["One two three four five", ""]  # under 5 words: empty
