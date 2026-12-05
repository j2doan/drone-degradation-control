"""D3's reward: the points each drone gets per 0.01 s step.

train_d3.py reads these numbers when it starts and saves a copy with the run
(data/d3/<name>/config.json), so every trained policy records its reward.

STILL_IN_AIR, DISTANCE_OFF_TARGET, SPINNING, LATE_TO_B and CRASHING are D1's selected
weights (training/d1_residual_ppo/rewards.py). D1's CORRECTION_SIZE has no meaning
without a PID to correct; D3 pays for changing its motor commands instead. TILTING and
COMMAND_CHANGE are D3's own: a TILTING of -3 (D1: -0.5852) and a charge for changing
the motor commands cut the motor jitter at the same crash rate.
"""

STILL_IN_AIR = 1.062  # every step the drone is flying
DISTANCE_OFF_TARGET = -2.053  # x distance to the moving target point [m]
TILTING = -3.0  # x (1 - cos tilt): 10 deg costs 0.046, 45 deg costs 0.88
SPINNING = -0.01619  # x |body spin rate|^2 [rad^2/s^2]
# x |change of the four capped motor commands since the previous step|^2 [N^2]
COMMAND_CHANGE = -0.2
# each step after the target point has stopped at B while the drone is still farther
# than 0.10 m from B (the "arrived" distance of analysis/metrics.py)
LATE_TO_B = -0.2621
# once, on the step the drone crashes or is lost (more than 3 m from its target point);
# the flight then ends
CRASHING = -155.4
