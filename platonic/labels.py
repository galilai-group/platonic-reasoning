"""The label a text names, as each domain is scored."""

import importlib

#: domains labelled by species
SPECIES = ("insectfrog", "bioacoustics")


def labeler(tab):
    """A domain's text -> label function (None when the text names none)."""
    if tab in ("eeg", "wearable", "lungsound") + SPECIES:
        mod = importlib.import_module(f"platonic.modalities.{tab}")
        if tab == "lungsound":
            return lambda t: frozenset(mod.findings(t)) or None
        return mod.stage if tab == "eeg" else mod.activity if tab == "wearable" else mod.parse
    from platonic.modalities import physics

    def phys(t):
        p = physics.parse(t)
        return p["system"] and (p["system"], *(p[q] for q in physics.SYSTEMS[p["system"]][0]))

    return phys


def item_label(tab, label, refs):
    """An input's label: that of its first reference (species domains: the first reference naming one)."""
    refs = [str(r) for r in refs]
    return next((x for x in map(label, refs) if x), None) if tab in SPECIES else label(refs[0])
