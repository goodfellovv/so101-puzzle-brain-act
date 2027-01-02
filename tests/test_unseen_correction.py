"""Contract checks of the optional corrective ACT head."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import torch
from torch import nn

from brain_act import corrective_policy as policy


def test_runtime_module_does_not_depend_on_demonstrators_or_scene():
    source = ast.parse(Path(policy.__file__).read_text())
    imports = []
    for node in ast.walk(source):
        if isinstance(node, ast.ImportFrom):
            imports.append(node.module)
        elif isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
    assert set(imports) <= {"torch", "torch.nn", "brain_act.closed", "brain_act.neural"}
    assert tuple(inspect.signature(policy.CorrectiveACT.forward).parameters) == (
        "self",
        "wrist",
        "q",
        "goal",
        "hidden",
    )
    assert tuple(inspect.signature(policy.MotionQuery.forward).parameters) == (
        "self",
        "chunk",
        "q",
        "state",
    )


def test_conditional_corrective_priors_and_gradient():
    with torch.random.fork_rng():
        torch.manual_seed(645912)
        net = policy.ObservedSquare()
        # A fitted attention window is inside the field of view.
        nn.init.uniform_(net.window.weight, -0.25, 0.25)
        nn.init.uniform_(net.window.bias, -0.65, 0.65)
        rgb = torch.rand(4, 3, 160, 160, requires_grad=True)
        reference = torch.rand(4, 4, 3, 24, 24, requires_grad=True)
        site = torch.rand(4, 2, requires_grad=True)
        piece = torch.eye(4)
        scores = net(rgb, site, reference, piece)
        assert scores.shape == (4, 2)
        torch.testing.assert_close(scores.sum(1), torch.ones(4))
        for i in range(4):
            single = net(
                rgb[i : i + 1], site[i : i + 1], reference[i : i + 1], piece[i : i + 1]
            )
            torch.testing.assert_close(single, scores[i : i + 1])
        scores[:, 1].mean().backward()
        for v in [rgb, reference, site]:
            assert torch.isfinite(v.grad).all()
            assert (v.grad.flatten(1).abs().sum(1) > 0).all()
        assert all(
            w.grad is not None and torch.isfinite(w.grad).all()
            for w in net.parameters()
        )


def test_independent_visual_evidence_can_change_the_action():
    clear = torch.tensor([[0.0, 6.0]])
    uncertain = torch.tensor([[3.0, 0.0]])
    judge = policy.ObservedSquare.joint
    assert judge(clear, clear).argmax(1).item() == 1
    assert judge(uncertain, clear).argmax(1).item() == 0
    assert judge(clear, uncertain).argmax(1).item() == 0


def test_reference_selection_works_with_five_kits():
    class Empty(nn.Module):
        def initial(self):
            return (torch.zeros(1, 6),) * 4

    with torch.random.fork_rng():
        torch.manual_seed(3522)
        bank = torch.rand(4, 30, 3, 24, 24)
        head = policy.CorrectiveACT(Empty(), bank)
        kit = torch.eye(5)
        face = torch.eye(6)[[4, 0, 1, 3, 5]]
        view = head.reference(face, kit)
        assert torch.equal(view, bank[:, [4, 6, 13, 21, 29]].transpose(0, 1))
        assert torch.count_nonzero(head.initial()[3]) == 0


def test_recurrent_command_is_one_of_the_learned_vectors():
    with torch.random.fork_rng():
        torch.manual_seed(137684)
        branch = policy.CorrectiveReadout(two_scale=True)
        cell = torch.eye(4)
        location = torch.rand(4, 2)
        q = torch.randn(4, 6)
        chunk = branch.chunk(cell, location)
        h = branch.reader.initial(4)
        assert chunk.shape == (4, 300, 6)
        for t in range(4):
            out, h = branch(cell, location, q, h)
            assert out.shape == (4, 6) and torch.isfinite(out).all()
            assert (chunk == out[:, None]).all(2).any(1).all()
            assert torch.equal(h[:, -6:], out)
            if t % 2:
                q = out.detach()


def test_neural_return_checker_observes_both_images():
    with torch.random.fork_rng():
        torch.manual_seed(92876)
        net = policy.ReturnView()
        a, b = [torch.rand(2, 3, 60, 24, requires_grad=True) for _ in range(2)]
        net(a, b)[:, 1].sum().backward()
        assert a.grad.abs().max() > 0 and b.grad.abs().max() > 0
