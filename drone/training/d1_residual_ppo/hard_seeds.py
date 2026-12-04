"""Severe-fault seeds: the first seeds >= first_seed whose faulty motor loses 40-49% of
its thrust (tune_d1.py adds 50 of them to the validation and to the test seeds).

sample_fault draws the motor and the loss before the onset, so a seed's loss does not
depend on its route and is known without flying it.
"""

from faults.thrust_loss import sample_fault

LOSS_BAND = (0.40, 0.49)
COUNT = 50


def loss(seed: int) -> float:
    # a long travel time: the onset is irrelevant here, only the loss is used
    return sample_fault(seed, 100.0).loss


def severe_seeds(first_seed: int, count: int = COUNT) -> list[int]:
    """The first `count` seeds >= first_seed whose loss is in LOSS_BAND."""
    seeds, seed = [], first_seed
    while len(seeds) < count:
        if LOSS_BAND[0] <= loss(seed) < LOSS_BAND[1]:
            seeds.append(seed)
        seed += 1
    return seeds
