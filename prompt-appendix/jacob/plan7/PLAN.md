# Research Direction for Quarter 2

## Summary
This plan was for brainstorming a concrete research direction for Quarter 2, before asking our Professor for advice. The main idea was a higher-level AI layer working alongside the trained PPO policies. A teammate discussion about the 49.3% thrust-loss limit, spinning, and papers fed into it. A set of notes on presentation feedback was added at the end. The Quarter 1 wrap-up tasks were listed but deliberately left for later.

## Where we were
- All four drones (D0, D1, D2, D3) were finished as of this plan.
- Tasks still open to wrap up Quarter 1 (not part of this plan):
  - integrate D0 to D3 cleanly into the main pipeline;
  - finish the written report;
  - finish and polish the presentation slides;
  - commit and push the deliverables.
- We had received outside advice on our methods. For D1: "Why did you use a MOTPE? Instead of MOTPE directly, you can use rewards based on normalized error estimates, along with domain randomization. That should make things simpler and better too!" We were still discussing whether to change methods this late and retrain everything again, or save that for Quarter 2.
- Our Professor had left a short note about the feasibility of higher AI layers on our best drone. It needed more detail.

## Prompts and decisions (in order)

### 1. The immediate task
> "Brainstorm and develop a concrete research direction for quarter 2."

> "I am discussing with my group what we can investigate for quarter 2. Recently we briefly discussed the feasibility of higher AI layers on our best drone, as per a short note from our Professor. However, this needs to be expanded on, or at least thought out in more detail. We want to create a concrete plan first, then ask our Professor for more advice."

Decision: the Quarter 1 wrap-up tasks are "not for this plan; there is something more urgent."

### 2. My written idea: a higher-level AI layer
> "I want to investigate how we could add a higher-level AI layer that works alongside our trained PPO policies. The PPO policy would handle low-level control, keeping the drone stable even with a damaged motor, while the AI layer would handle higher-level decisions such as detecting which motor is failing, rerouting, or deciding when to land."

> "One open question is how the two should share control, since the PPO policy reacts many times per second while a larger AI model is much slower. We would compare this combined system against our Quarter 1 drones on recovery time, distance from the planned path and crash rate."

> "We also hope to test our best policy on a physical drone in a university robotics lab. However, this depends on how well our policy performs in simulation, as well as the lab's budget and the hardware being developed by its PhD students. We see this as a long shot that might not even be feasible, rather than a planned milestone."

Decision: the physical-drone test is a long shot, not a planned milestone.

### 3. Teammate chat excerpt
Pasted in as context. Names are replaced by roles.

Teammate A:
> "Right now I'm investigating a slightly different question. I noticed that a lot of the crashes from training are faults that come very close to the 49.3% thrust loss rate, and there are essentially none below, say, 47% or so. So I'm looking at how we can push the boundary and make these drones more robust to scenarios as close to 49.3% as possible. More specifically, they all pretty much start crashing at around 48.5%. The main challenge is that as the thrust loss gets closer to that limit (49.3%), the correction from the model mainly tries to maintain the direction and altitude of the drone, and correcting it uses some of the thrust needed to climb back to the target altitude. For example, with 48% loss there was only about 0.25 m/s^2 of climb left."

Me:
> "Is this a trade-off that we can accept though? For example, I would be fine with sacrificing a bit of altitude if it doesn't crash and reaches goal point B. As long as the drone doesn't go completely off course, it can deviate at a REASONABLE distance (though we would have to be more specific with our thresholds). I'm wondering if this could somehow tie into an AI layer."

Teammate B:
> "Some of the papers I read talk about this in the context of missions or tasks. Out in the field, I would say people wouldn't be so concerned with whether a drone can stay on some path as perfectly and optimally as possible, as long as it gets the job done. So some experiments' fail conditions were not based on how well it flies overall but on whether it gets the job done, i.e. getting to the goal without crashing. I guess this would be most applicable to things like payload deliveries."

Teammate A:
> "This proposal does sound interesting, but as Teammate B mentioned, I think it is a bit more compelling to analyze the capability of the drone to get to the target. From what I've been analyzing for the last couple of days, it could be interesting to see how we can push the boundary a bit regarding the thrust losses to get as close to 49.3% as possible. There actually was a result where, after a drone lost a propeller or two, you can make it spin to remain airborne and controllable. It is described in a paper on the stability and control of a quadrocopter despite the complete loss of one, two or three propellers (2014). The main difference between that study and ours is that in theirs the drone is explicitly told about the fault, whereas for us a learned controller has to identify the fault."

Teammate B:
> "Yeah, our experimental design doesn't really follow what most others have done, because our drones have to detect the anomalies themselves while actively flying and learning, rather than having faults input at known points."

[screenshots of a teammate discussion omitted]

> "We are still in the process of discussing this, but I want thoughts first. Ask questions."

Decision: I wanted the AI's thoughts and questions before settling on a direction.

### 4. My notes from the current conversation
- 49.3% is the physical limit for the drone.
- A paper studied drones with several damaged motors. To prolong flight and keep control, they got the drone spinning, which let it go further and stay controllable.
- In that study the drone was explicitly told about the fault. In ours, the drone does not see the fault.
- Idea: have our drones spin and see whether that pushes the boundary. This is only one method; other areas could be investigated too.
- Agentic AI layer: "how about a deep learning model? This idea is not thoroughly fleshed out yet, but could be worth considering if the potential is high."
- Extra sensors: add a camera, for example one facing downward to see the drone's height. It wouldn't change the crash rate, but might help with height change.
  - This may not be feasible. Camera input goes through a convolutional network and is about 4x slower, which is why we dropped the idea earlier. Motion blur is also an issue.
  - Alternative: an event camera. Each pixel reports its own brightness change independently, instead of taking one full frame. It is good for high-speed tracking, has minimal motion blur, and uses less data, power and resources. It might be worth exploring.

[screenshots of a teammate discussion omitted]

- In recent research, little has been done on purely PPO models, which is basically what D3 is. Maybe we can explore this further.

Decision: these were listed as candidate directions, not chosen. The spin idea, the AI layer, an event camera and a pure-PPO study were all left open.

### 5. Presentation feedback (personal notes, kept apart from the immediate task)
> "In D0 observations and control, why is it collecting spin rate data? That is not normal. Noisy gyro / IMU, and everything else seems fine, but I couldn't quite remember why it collects it off the top of my head."

> "The two objectives (gate + weighted sum) and MOTPE were a fantastic idea. However, one of the PhD students was confused by this decision, saying: 'Instead of MOTPE directly, you can use rewards based on normalized error estimates, along with domain randomization. That should make things simpler and better too.' What do you think of this?"

The AI answered both questions from the code. I recorded this as a summary, not as my own decision:
- **Spin rate.** It is the drone's body rotation rate from the gyroscope, which is half of an IMU. It is not propeller speed. D0's attitude controller uses it to damp wobble. The simulated gyro has noise and bias, and D1's inputs include the same noisy gyro and accelerometer but never the fault. Position, velocity and orientation are still exact, which assumes a perfect state estimator. A physical drone would need to estimate them, so the limitations section of `drone/README.md` should say so.
- **Slide fix.** The D0 observations slide had a card saying velocity is "not seen". D0 does use velocity, as the error between the target's velocity and the drone's. Accelerometer and past commands are correctly unseen. The card should be reworded.
- **MOTPE versus normalized rewards plus domain randomization.**
  - Normalizing fixes units but not the trade-off between crashing, precision, smoothness and effort. That trade-off is what the search maps.
  - It also adds its own constants.
  - The reward is only a proxy for crash rate and arrival.
  - The weights matter: in hand-tuned sweeps, raising the distance weight cut recovery from 3.08 s to 1.49 s.
  - We already randomize the route, the motor, fault size and onset, motor constants and IMU bias and noise. We do not randomize mass, inertia, drag, wind, delay or the start state, which would be essential for a physical drone.
- **Suggested response.**
  - Do not retrain for Quarter 1.
  - List "no normalized-reward baseline" under limitations.
  - Put the suggestion in Quarter 2 as an experiment: a normalized reward with broader randomization, a handful of settings instead of 32 trials, judged by the same gates and seeds as D1.
  - Admit the tuning asymmetry: D1 got a 32-trial search, D2 reuses D1's reward, and D3 used two hand-set settings.
  - Suggested reply to the PhD student: normalizing is a sensible simplification and we will test it as a baseline in Quarter 2; we tuned the weights because the reward is only a proxy for crash rate and arrival; we already randomize faults, routes, motor constants and sensor noise, and will add physical parameters for hardware.

Decision: no retraining now. The normalized-reward baseline and broader domain randomization became Quarter 2 candidates.

## Tools
Claude Code (Claude Opus 5.5 and Sonnet 5.5)

## How it was tested
Nothing was run. This plan was a discussion and a written proposal. The only checks were the AI's reading of the existing code to answer the spin-rate and randomization questions.

## Outcome (for reference)
A written Quarter 2 proposal and a 6-slide deck came out of this plan.
