# remote_sensing-train: 19,643 pairs that only fit maps

The training images of both halves with their captions (NWPU 8,733, RSICD 8,733, UCM 1,680, Sydney 497; NWPU capped at
RSICD's count, seed 0). Only fits maps (`fit:remote_sensing-train:<k>`, platonic/levels.py); never a test or
validation row. Built by `python -m scripts.train_pairs remote_sensing`.
