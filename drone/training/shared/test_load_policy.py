"""Self-test for training/shared/load_policy.py (needs the MuJoCo venv).

Run: .venv-mujoco/Scripts/python training/shared/test_load_policy.py (or with pytest)
"""

import pathlib
import sys
import tempfile
from types import SimpleNamespace

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # drone/

import torch
from core.drone_registry import DRONES, OBS_NAMES, Policy, register_policy

from training.shared.load_policy import TorchScriptPolicy


class Constant(torch.nn.Module):
    def __init__(self, value: float):
        super().__init__()
        self.value = value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.full((x.shape[0], 4), self.value)


def _saved(value: float, folder: str) -> str:
    path = f"{folder}/policy_{value}.pt"
    torch.jit.script(Constant(value)).save(path)
    return path


def test_loads_and_clips():
    with tempfile.TemporaryDirectory() as tmp:
        policy = TorchScriptPolicy(_saved(50.0, tmp))
        assert isinstance(policy, Policy)
        out = policy.act(torch.zeros(3, len(OBS_NAMES)))
        assert out.shape == (3, 4) and torch.equal(out, torch.ones(3, 4))


def test_zero_policy_flies_like_d0():
    # a D1 that never corrects must fly exactly like the PID drone in MuJoCo
    from simulators import mujoco_backend
    from simulators.test_mujoco_backend import make_args

    args = make_args()
    world = mujoco_backend.make_world(args, SimpleNamespace(viewer=None))
    with tempfile.TemporaryDirectory() as tmp:
        register_policy("d1", TorchScriptPolicy(_saved(0.0, tmp)))
        try:
            for seed in (0, 1, 2):
                rows = {}
                for name in ("d0", "d1"):
                    flight = mujoco_backend.prepare_flight(
                        args, world, seed, DRONES[name]
                    )
                    rows[name] = list(mujoco_backend.fly(args, world, flight))
                assert rows["d0"] == rows["d1"], seed
                print(
                    f"  seed {seed}: d1 (zero correction) == d0, "
                    f"{len(rows['d0'])} steps"
                )
        finally:
            DRONES["d1"].policy = None


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"[OK] {fn.__name__}")
    print(f"[OK] {len(tests)} tests passed")
