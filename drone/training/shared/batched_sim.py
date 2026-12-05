"""Batched drone simulator for training the learned drones: many flights at once.

Plain PyTorch, no Isaac Sim or MuJoCo, so 4096 drones step in a few milliseconds. On
the GPU it runs with Isaac Lab's Python only because that environment has CUDA PyTorch
and rsl_rl; Isaac Sim is never started.

Each drone flies one seeded flight like the batch runner: a curved route (from a pool of
routes drawn once with sample_path), a random thrust loss on one motor (some flights
stay healthy), seeded motor parameters and IMU noise, our PID, and a policy correction
of up to RESIDUAL_SCALE newtons per motor. A step runs in the order of
simulators/mujoco_backend.py: PID -> thrusts -> + correction -> 6 N cap -> motor model
-> fault on the motor output -> physics. The physics is one rigid body (ARL Robot 1
mass, inertia and allocation matrix from the MuJoCo model, no drag);
test_batched_sim.py and check_batched_sim.py compare it with MuJoCo and Isaac.

mode="replace" flies D3 instead (PPO, no controller): the PID is not run and the action
is the four motor thrusts themselves (load_policy.action_to_thrust: -1..1 -> 0..6 N).
Everything after that is the same chain: cap -> motor model -> fault -> physics.

A flight ends with a crash (the crash rule of analysis/metrics.py) or when its run time
is over (a time-out). In "replace" mode a drone farther than LOST_DIST from its target
point is also ended as a crash: nothing else stops a drone without a controller from
flying away. Finished drones start a new flight at once. The observation is
core/drone_registry.make_observation, so a trained policy flies in the normal scripts
unchanged.

Simulator-independent: numpy + torch only.

Usage:
    from training.d1_residual_ppo import rewards

    sim = BatchedDroneSim(num_envs=4096, rewards=rewards, device="cuda")
    obs = sim.obs  # (N, len(OBS_NAMES))
    # action (N, 4) in [-1, 1]; finished drones restart before the next obs
    obs, reward, crashed, timed_out = sim.step(action)
"""

import math

import numpy as np
import torch
from analysis.metrics import (
    ARRIVE_TOL,
    CRASH_GRACE_T,
    CRASH_MAX_TILT_DEG,
    CRASH_MIN_Z,
)
from controllers.pid import GRAVITY, CascadedPID, quat_mul, quat_to_rotmat
from core.drone_registry import NUM_MOTORS, OBS_NAMES, combine, make_observation
from core.flight_setup import MAX_MOTOR_THRUST, SIM_DT
from faults.thrust_loss import HOVER_MARGIN, POST_FAULT_T, run_duration, sample_fault
from motors.thruster import ThrusterModel
from paths.curve import LENGTH_RANGE, sample_path
from sensors.noise import ImuNoise
from simulators.mujoco_backend import ALLOCATION, INERTIA, MASS

from training.shared.load_policy import action_to_thrust

# Training seeds start here, far above the evaluation seeds (0, 1, 2, ...).
TRAIN_SEED_BASE = 1_000_000
REWARD_NAMES = (
    "STILL_IN_AIR",
    "DISTANCE_OFF_TARGET",
    "TILTING",
    "SPINNING",
    "CORRECTION_SIZE",
    "LATE_TO_B",
    "CRASHING",
)
# D3 has no correction to keep small; it pays for changing its motor commands instead
D3_REWARD_NAMES = tuple(
    "COMMAND_CHANGE" if k == "CORRECTION_SIZE" else k for k in REWARD_NAMES
)
MODES = ("residual", "replace")  # D1/D2, D3 (core/drone_registry.MODES without "pid")
# [m]; "replace" mode only: a drone this far from its target point has flown away
LOST_DIST = 3.0


class BatchedDroneSim:
    """N drones, each flying its own seeded flight with a residual correction (D1/D2),
    or with the policy commanding the motors itself (D3, mode="replace")."""

    num_actions = NUM_MOTORS
    num_obs = len(OBS_NAMES)

    def __init__(
        self,
        num_envs: int,
        rewards,
        device="cpu",
        seed: int = 0,
        speed: float = 0.5,
        hold: float = 3.0,
        max_thrust: float = MAX_MOTOR_THRUST,
        healthy_frac: float = 0.2,
        num_routes: int = 2048,
        seeds=None,
        mode: str = "residual",
    ):
        """rewards: any object with the REWARD_NAMES attributes (a rewards.py module);
        with mode="replace", the D3_REWARD_NAMES attributes.

        seeds: fixed flight seeds, one per drone (no restarts); default random. With
        fixed seeds a flight matches the batch runner's flight of that seed: seed 0 is
        healthy, every other seed gets sample_fault (healthy_frac is ignored), and each
        drone gets that seed's motors and IMU noise.
        """
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
        self.mode = mode
        names = REWARD_NAMES if mode == "residual" else D3_REWARD_NAMES
        self.reward_weights = {k: float(getattr(rewards, k)) for k in names}
        self.num_envs, self.device = num_envs, torch.device(device)
        self.speed, self.hold, self.max_thrust = speed, hold, max_thrust
        self.healthy_frac = healthy_frac
        self.rng = np.random.default_rng(seed)
        n, dev = num_envs, self.device
        # longest possible flight: the longest path, then the longer of hold and the
        # time a late fault keeps the run going
        longest = LENGTH_RANGE[1] / speed + max(hold, POST_FAULT_T - HOVER_MARGIN)
        self.max_steps = math.ceil(longest / SIM_DT) + 1

        self.alloc = torch.tensor(ALLOCATION, dtype=torch.float32, device=dev)
        self.alloc_pinv = torch.linalg.pinv(self.alloc)  # (4, 6): wrench -> thrusts
        self.inertia = torch.tensor(INERTIA, dtype=torch.float32, device=dev)
        self.pid = CascadedPID(
            num_envs=n,
            mass=MASS,
            inertia=torch.diag(self.inertia),
            dt=SIM_DT,
            device=dev,
        )
        self.motors = ThrusterModel(SIM_DT, num_envs=n, device=dev)
        self.fixed_seeds = None if seeds is None else [int(s) for s in seeds]
        if self.fixed_seeds is not None and len(self.fixed_seeds) != n:
            raise ValueError("seeds must have one entry per drone")
        # one noise stream for all drones, or (fixed seeds) each seed's own stream
        self.noise = (
            ImuNoise(seed, num_envs=n, device=dev)
            if self.fixed_seeds is None
            else [ImuNoise(s, num_envs=1, device=dev) for s in self.fixed_seeds]
        )

        def zeros(*shape, dtype=torch.float32):
            return torch.zeros(n, *shape, dtype=dtype, device=dev)

        self.pos, self.vel, self.ang_vel = zeros(3), zeros(3), zeros(3)
        self.quat = zeros(4)
        self.last_thrust = zeros(NUM_MOTORS)  # capped command of the previous step
        # what the IMU reads lags one step (as MuJoCo's sensors): the previous step's
        # delivered thrust and body rate
        self.prev_applied, self.prev_ang_vel = zeros(NUM_MOTORS), zeros(3)
        self.step_count = zeros(dtype=torch.long)
        self.run_steps = zeros(dtype=torch.long)
        self.fault_motor = zeros(dtype=torch.long)
        self.fault_keep = torch.ones(n, device=dev)  # 1 - loss
        self.fault_onset = torch.full((n,), math.inf, device=dev)
        self.route = zeros(dtype=torch.long)  # index into the route pool
        self.flight_seed = np.zeros(n, dtype=np.int64)
        # Drawing a path takes a few ms, so routes come from a pool built once.
        # shortcut: num_routes distinct routes (faults and motors are new every
        # flight); raise num_routes if the policy overfits to the routes.
        route_seeds = self.fixed_seeds or [
            int(s) for s in self.rng.integers(TRAIN_SEED_BASE, 2**31 - 1, num_routes)
        ]
        self._build_routes(route_seeds)
        self.reset(list(range(n)))
        self._sense()

    # ---- flights
    def _build_routes(self, route_seeds) -> None:
        """Per-step target position and velocity of every route in the pool."""
        times = np.arange(self.max_steps) * SIM_DT
        sp_pos, sp_vel, start, travel = [], [], [], []
        for seed in route_seeds:
            path = sample_path(seed)
            pos, vel = path.setpoints(times, self.speed)
            sp_pos.append(pos)
            sp_vel.append(vel)
            start.append(path.start)
            travel.append(path.travel_time(self.speed))

        def tensor(x):
            return torch.tensor(np.array(x), dtype=torch.float32, device=self.device)

        self.sp_pos, self.sp_vel = tensor(sp_pos), tensor(sp_vel)  # (P, steps, 3)
        self.route_start, self.route_travel = tensor(start), travel
        self.route_goal = self.sp_pos[:, -1]  # the target rests at B at the end
        self.route_travel_t = tensor(travel)

    def reset(self, env_ids) -> None:
        """Start a new flight for each drone in env_ids (list of ints)."""
        env_ids = [int(i) for i in env_ids]
        if not env_ids:
            return
        fixed = self.fixed_seeds is not None
        routes, run_steps, motor, keep, onset = [], [], [], [], []
        for i in env_ids:
            seed = (
                self.fixed_seeds[i]
                if fixed
                else int(self.rng.integers(TRAIN_SEED_BASE, 2**31 - 1))
            )
            route = i if fixed else int(self.rng.integers(len(self.route_travel)))
            travel = self.route_travel[route]
            healthy = seed == 0 or (not fixed and self.rng.random() < self.healthy_frac)
            fault = None if healthy else sample_fault(seed, travel)
            self.flight_seed[i] = seed
            routes.append(route)
            run_steps.append(int(run_duration(travel + self.hold, fault) / SIM_DT))
            motor.append(0 if fault is None else fault.motor)
            keep.append(1.0 if fault is None else 1.0 - fault.loss)
            onset.append(math.inf if fault is None else fault.onset_t)
            if fixed:  # the motors of the batch runner's flight with this seed
                self.motors.reset(seed, env_ids=[i])
        ids = torch.tensor(env_ids, device=self.device)
        if not fixed:
            self.motors.reset(int(self.rng.integers(2**31 - 1)), env_ids=ids)

        def put(target, values, dtype=torch.float32):
            target[ids] = torch.tensor(values, dtype=dtype, device=self.device)

        put(self.route, routes, torch.long)
        put(self.run_steps, run_steps, torch.long)
        put(self.fault_motor, motor, torch.long)
        put(self.fault_keep, keep)
        put(self.fault_onset, onset)
        self.pos[ids] = self.route_start[self.route[ids]]
        for t in (self.vel, self.ang_vel, self.last_thrust, self.prev_applied):
            t[ids] = 0.0
        self.prev_ang_vel[ids] = 0.0
        self.quat[ids] = torch.tensor([0.0, 0.0, 0.0, 1.0], device=self.device)
        self.step_count[ids] = 0
        self.pid.reset(ids)
        if not fixed:
            self.noise.reset(env_ids)

    # ---- one step
    def _targets(self):
        k = self.step_count.clamp(max=self.max_steps - 1)
        return self.sp_pos[self.route, k], self.sp_vel[self.route, k]

    def clean_imu(self):
        """Noise-free IMU (acc, gyro) (N, 3) each, one step behind like MuJoCo's."""
        acc = torch.zeros_like(self.pos)
        # proper acceleration of a drag-free body: the thrust along body z, over mass
        acc[:, 2] = self.prev_applied.sum(dim=1) / MASS
        return acc, self.prev_ang_vel

    def _sense(self) -> None:
        """Read the noisy IMU once per step; the PID and the policy both use it."""
        acc, gyro = self.clean_imu()
        if self.fixed_seeds is None:
            self.acc, self.gyro = self.noise.apply(acc, gyro)
            return
        noisy = [
            n.apply(acc[i : i + 1], gyro[i : i + 1]) for i, n in enumerate(self.noise)
        ]
        self.acc = torch.cat([a for a, _ in noisy])
        self.gyro = torch.cat([g for _, g in noisy])

    @property
    def obs(self) -> torch.Tensor:
        """What the policy sees now (N, len(OBS_NAMES)), with the noisy IMU."""
        sp, sp_vel = self._targets()
        return make_observation(
            self.pos,
            self.vel,
            self.quat,
            self.acc,
            self.gyro,
            sp,
            sp_vel,
            self.last_thrust,
        )

    def step(self, action: torch.Tensor):
        """Fly one 0.01 s step with `action` (N, 4), clipped to [-1, 1]: the
        corrections ("residual" mode) or the motor commands themselves ("replace").

        Returns (obs, reward, crashed, timed_out); drones that crashed or timed out
        have already started a new flight, and obs is their first observation.
        """
        action = action.to(self.device).clamp(-1.0, 1.0)
        sp, sp_vel = self._targets()
        t = self.step_count * SIM_DT
        if self.mode == "residual":
            # spin rate from the noisy gyro, as in the simulator backends
            wrench = self.pid.compute(
                self.pos, self.vel, self.quat, self.gyro, sp, sp_vel
            )
            thrust_cmd = (wrench @ self.alloc_pinv.T).clamp(min=0.0)
            thrust_cmd = combine(thrust_cmd, action, "residual").clamp(min=0.0)
            self.pid.set_saturated((thrust_cmd > self.max_thrust).any(dim=1))
        else:  # D3: no PID, the policy's thrusts go straight to the cap
            thrust_cmd = combine(None, action_to_thrust(action), "replace").clamp(
                min=0.0
            )
        capped = thrust_cmd.clamp(max=self.max_thrust)
        self.thrust_cmd = thrust_cmd  # before the cap, as the flight CSV logs it
        if self.mode == "replace":
            # step-to-step change of the capped commands [N]; a flight's first step
            # has no previous command
            first = (self.step_count > 0).unsqueeze(1)
            command_change = (capped - self.last_thrust) * first
        applied = self.motors.step(capped)
        # the fault scales the faulty motor's delivered thrust from its onset on
        hit = torch.nn.functional.one_hot(self.fault_motor, NUM_MOTORS).bool()
        hit &= (t >= self.fault_onset).unsqueeze(1)
        applied = torch.where(hit, applied * self.fault_keep.unsqueeze(1), applied)
        self.prev_applied, self.prev_ang_vel = applied, self.ang_vel.clone()
        self.last_thrust = capped
        self._integrate(applied)
        self.step_count += 1

        # crash rule of analysis/metrics.py, on the new state
        rot = quat_to_rotmat(self.quat)
        cos_tilt = rot[:, 2, 2]
        crashed = (
            (self.pos[:, 2] < CRASH_MIN_Z) & (self.step_count * SIM_DT > CRASH_GRACE_T)
        ) | (cos_tilt < math.cos(math.radians(CRASH_MAX_TILT_DEG)))
        if self.mode == "replace":
            crashed = crashed | ((sp - self.pos).norm(dim=1) > LOST_DIST)
        timed_out = (self.step_count >= self.run_steps) & ~crashed
        w = self.reward_weights
        # the target point has stopped at B, but the drone has not arrived
        late = (t >= self.route_travel_t[self.route]) & (
            (self.route_goal[self.route] - self.pos).norm(dim=1) > ARRIVE_TOL
        )
        reward = (
            w["STILL_IN_AIR"]
            + w["DISTANCE_OFF_TARGET"] * (sp - self.pos).norm(dim=1)
            + w["TILTING"] * (1.0 - cos_tilt)
            + w["SPINNING"] * self.ang_vel.pow(2).sum(dim=1)
            + (
                w["CORRECTION_SIZE"] * action.pow(2).sum(dim=1)
                if self.mode == "residual"
                else w["COMMAND_CHANGE"] * command_change.pow(2).sum(dim=1)
            )
            + w["LATE_TO_B"] * late.float()
            + w["CRASHING"] * crashed.float()
        )
        done = crashed | timed_out
        if self.fixed_seeds is None:
            self.reset(done.nonzero().flatten().tolist())
        self._sense()
        return self.obs, reward, crashed, timed_out

    def _integrate(self, thrust: torch.Tensor) -> None:
        """Rigid-body step (semi-implicit Euler) under the 4 delivered thrusts [N]."""
        wrench = thrust @ self.alloc.T  # (N, 6) body frame: [0, 0, Fz, Tx, Ty, Tz]
        rot = quat_to_rotmat(self.quat)
        acc = rot[:, :, 2] * (wrench[:, 2:3] / MASS)
        acc[:, 2] -= GRAVITY
        w, inertia = self.ang_vel, self.inertia
        ang_acc = (wrench[:, 3:] - torch.cross(w, w * inertia, dim=1)) / inertia
        self.vel = self.vel + SIM_DT * acc
        self.pos = self.pos + SIM_DT * self.vel
        self.ang_vel = w + SIM_DT * ang_acc
        spin = torch.cat([self.ang_vel, torch.zeros_like(w[:, :1])], dim=1)
        q = self.quat + 0.5 * SIM_DT * quat_mul(self.quat, spin)
        self.quat = q / q.norm(dim=1, keepdim=True)
