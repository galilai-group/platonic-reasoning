"""Insect, frog and other non-bird animal sounds: the bioacoustics anchor and scorer over this domain's species."""

import functools

from platonic.modalities import bioacoustics

TABLE = bioacoustics.ROOT / "data/domains/insectfrog/species.csv"
PRIMARY = "species_acc"  # the reported score
MODELS = set()  # bioacoustics' anchor
parse = functools.partial(bioacoustics.parse, table=TABLE)
score = functools.partial(bioacoustics.score, table=TABLE)
