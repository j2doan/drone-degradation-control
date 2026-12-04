"""Weights of the policy selection rule.

The rule first drops every policy whose crash rate on survivable faults is above
CRASH_GATE, then every policy whose no-arrival rate (survivable faults flown without a
crash but never within 0.10 m of B) is above ARRIVAL_GATE. The rest are ranked by the
weighted score
S = sum(w_i * m_i / m_i(ref)) / sum(w_i), over the metrics m_i of the faulted flights
that did not crash. S = 1.0 means as good as the reference policy; lower is better.
"""

CRASH_GATE = 0.02  # largest accepted crash rate on survivable faults (0.02 = 2 in 100)
ARRIVAL_GATE = 0.02  # largest accepted no-arrival rate on survivable faults
W_DURATION = 1.0  # mission duration: median time to arrive within 0.10 m of B
W_RECOVERY = 1.0  # median recovery time after the fault
W_MAX_TILT = 1.0  # risky maneuvers: median largest tilt
W_SMOOTHNESS = 1.0  # median step-to-step change of the motor commands
