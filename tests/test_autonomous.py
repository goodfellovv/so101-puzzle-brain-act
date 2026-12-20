"""Contract checks and tests with the published development weights."""

import ast
import inspect
import textwrap
from pathlib import Path

import pytest
import torch

from brain_act import autonomous as policy

ROOT = Path("checkpoints/autonomous")


def checkpoint(name):
    p = ROOT / (name + ".pt")
    if not p.is_file():
        pytest.skip(f"Install {p} from the autonomous-vla branch")
    return p


def test_policy_is_independent_of_physics_and_teachers():
    imports = ast.parse(inspect.getsource(policy))
    for node in ast.walk(imports):
        if isinstance(node, ast.ImportFrom):
            assert node.module in {"torch", "brain_act.neural", "brain_act.adapted"}
        if isinstance(node, ast.Import):
            assert all(i.name == "torch" for i in node.names)


@pytest.mark.parametrize("cls", [policy.GraspACT, policy.TurnACT, policy.OrientACT])
def test_no_external_phase_or_counter(cls):
    body = ast.parse(textwrap.dedent(inspect.getsource(cls.forward)))
    assert not any(
        isinstance(n, (ast.If, ast.IfExp, ast.For, ast.While)) for n in ast.walk(body)
    )
    names = {node.id for node in ast.walk(body) if isinstance(node, ast.Name)}
    assert not names.intersection(
        {"time", "timestep", "clock", "phase", "sim", "open", "seed"}
    )
    assert {"q", "hidden", "wrist"} <= names


@torch.inference_mode()
def test_every_command_is_directly_projected():
    torch.set_num_threads(1)
    torch.backends.nnpack.set_flags(False)
    m = policy.load_orient(checkpoint("u11"))
    assert isinstance(m.motor.commands, torch.nn.Bilinear)
    assert m.motor.commands.weight.shape == (6, 12, 13)
    observed = []
    m.motor.commands.register_forward_hook(lambda _, args, out: observed.append(out))
    q = torch.tensor([[1.3963, -1.047, 1.0477, 0.4365, 0.0, 0.0]])
    frame = torch.full((1, 3, 240, 320), 0.5)
    goal = torch.cat((torch.eye(4)[:1], torch.eye(6)[:1], torch.eye(4)[:1]), 1)
    memory = m.initial(q)
    for _ in range(3):
        a, release, memory = m(frame, q, goal, memory)
        assert observed.pop() is a and not observed
        assert torch.isfinite(a).all() and a.shape == (1, 6)
        assert not release.any()


@torch.inference_mode()
def test_composition_preserves_joint_projection_and_option_values():
    m = policy.load_orient(checkpoint("u11"))
    ref = policy.load_grasp(checkpoint("u06"))
    assert torch.equal(m.motor.commands.weight, ref.motor.commands.weight)
    sd = torch.load(checkpoint("u07"), weights_only=True, map_location="cpu")
    assert set(sd) == set(m.value.policy.state_dict())
    for k, v in m.value.policy.state_dict().items():
        assert k.startswith("values.") and torch.equal(sd[k], v)


def test_reward_model_does_not_cycle():
    from training.auto_value import assess, experience

    p = checkpoint("u07")
    if not Path("data/float/chains.npy").exists():
        pytest.skip("Extract floating/sequence.zip")
    m = policy.InHandPolicy()
    m.load_state_dict(torch.load(p, weights_only=True, map_location="cpu"))
    assert assess(m, experience())


@pytest.mark.parametrize("opening", ["u12", "u19"])
@torch.inference_mode()
def test_one_head_for_both_experts_and_goal_memory(opening):
    for name in (opening, "u15", "u16"):
        checkpoint(name)
    from brain_act.neural import text_input
    from task import COMMANDS, GOALS

    torch.set_num_threads(1)
    torch.backends.nnpack.set_flags(False)
    m = policy.load_attempt(ROOT, opening=opening)
    projected = []
    m.act.orient.motor.commands.register_forward_hook(
        lambda _, args, out: projected.append(out)
    )
    q = torch.tensor([[1.3963, -1.047, 1.0477, 0.4365, 0.0, 0.0]])
    frame = torch.full((1, 3, 240, 320), 0.5)
    for fruit, cmd in COMMANDS.items():
        text = text_input(cmd)
        start = m.initial(q)
        a, end, hidden = m(text, frame, frame, q, start)
        assert projected.pop() is a and not projected
        assert torch.isfinite(a).all() and end.item() <= 0
        goal = hidden[0][0]
        cell = int(goal[14:18].argmax())
        assert GOALS[fruit][cell] == (
            int(goal[:4].argmax()),
            int(goal[4:10].argmax()),
            int(goal[10:14].argmax()),
        )
        changed = frame * 0.2
        a, _, later = m(text, changed, frame, q, hidden)
        assert projected.pop() is a and not projected
        assert torch.equal(later[0], hidden[0])


def test_connected_control_has_no_external_branch():
    from training.auto_attempt import control

    for fn in (
        control,
        policy.FirstAttempt.forward,
        policy.OneCubeACT.forward,
        policy.OrientACT.features,
        policy.ReleaseACT.features,
    ):
        source = ast.parse(textwrap.dedent(inspect.getsource(fn)))
        assert not any(
            isinstance(n, (ast.If, ast.IfExp, ast.While, ast.For))
            for n in ast.walk(source)
        )
        names = {n.attr for n in ast.walk(source) if isinstance(n, ast.Attribute)}
        assert not names.intersection(
            {
                "load",
                "numpy",
                "tolist",
                "item",
                "qpos",
                "ctrl",
                "body",
                "site",
                "step",
                "advance",
            }
        )
