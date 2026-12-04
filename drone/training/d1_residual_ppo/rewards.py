"""D1's reward: the points each drone gets per 0.01 s step. Edit, then train.

train_d1.py reads these numbers when it starts and saves a copy with the run
(data/d1/<name>/config.json), so every trained policy records its reward.
"""

STILL_IN_AIR = 1.062  # every step the drone is flying
DISTANCE_OFF_TARGET = -2.053  # x distance to the moving target point [m]
TILTING = -0.5852  # x (1 - cos tilt): 10 deg costs 0.009, 45 deg costs 0.17
SPINNING = -0.01619  # x |body spin rate|^2 [rad^2/s^2]
CORRECTION_SIZE = -0.07253  # x |correction|^2 (all four at +-1: 4)
# each step after the target point has stopped at B while the drone is still farther
# than 0.10 m from B (the "arrived" distance of analysis/metrics.py)
LATE_TO_B = -0.2621
CRASHING = -155.4  # once, on the step the drone crashes (the flight then ends)
