"""Offline interventions. Never imported by evaluation or the networks."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from brain_act.neural import EVENTS, initial, load, text_input
from pixel_layout import layout
from pixel_render import PixelSim


@torch.inference_mode()
def audit(weight, log, export=None, adapted=False):
    if adapted:
        from brain_act.adapted import load as adapted_load

        net = adapted_load(weight)
        initialize = net.initial
    else:
        net = load(weight)
        initialize = initial
    torch.set_num_threads(1)
    torch.backends.nnpack.set_flags(False)
    env = PixelSim()
    other = PixelSim()
    try:
        # Only the synthetic comparison frames use the second table.
        layout(other, 916531, 0, "яблоко")
        env.reset("scatter_0")
        if adapted:
            from robust_scene import Rig

            plan_file = log.parent / "plan.json"
            if plan_file.exists():
                spec = json.loads(plan_file.read_text())["conditions"][int(log.stem)]
            else:
                spec = json.loads(log.with_suffix(".json").read_text())["conditions"]
            for table in (env, other):
                Rig(table).apply(spec)

        with np.load(log) as z:
            cmd = text_input(str(z["command"]))
            qpos = z["qpos"]
            top = torch.from_numpy(z["top0"])
            wrist = torch.from_numpy(z["wrist0"])
            u = z["raw"]
        q = torch.tensor(qpos[0, :6], dtype=torch.float32)[None]
        inputs = (cmd, top, wrist, q, initialize())
        model = torch.jit.freeze(torch.jit.trace(net, inputs, check_trace=False))
        if export:
            model.save(str(export))
        operators = sorted({n.kind() for n in model.inlined_graph.nodes()})
        forbidden = {
            "prim::If",
            "prim::Loop",
            "prim::PythonOp",
            "aten::atan2",
            "aten::pow",
            "aten::sin",
            "aten::cos",
            "aten::sqrt",
            "aten::atan",
            "aten::tan",
        }
        assert not forbidden.intersection(operators), forbidden.intersection(operators)
        baseline = initialize()
        alternative = initialize()
        trace = []
        reference = None
        for i in range(121):
            env.data.qpos[:] = qpos[i]
            mujoco.mj_forward(env.model, env.data)
            f = env.frames()
            t, w = [torch.from_numpy(f[c]) for c in ("top", "wrist")]
            q = torch.tensor(qpos[i, :6], dtype=torch.float32)[None]
            walt = w
            if i in (40, 80):
                other.data.qpos[:6] = qpos[i, :6]
                mujoco.mj_forward(other.model, other.data)
                walt = torch.from_numpy(other.frames(["wrist"])["wrist"])
            e, g, a, baseline = net(cmd, t, w, q, baseline)
            ee, gg, b, alternative = net(cmd, t, walt, q, alternative)
            np.testing.assert_array_equal(a[0].numpy(), u[i])
            assert torch.equal(e, ee) and torch.equal(g, gg)
            if adapted:
                if reference is None:
                    reference = (baseline[0][-1], baseline[1][-1])
                assert all(
                    torch.equal(base, part[-1])
                    for base, part in zip(reference, baseline, strict=True)
                )
            if i in (40, 80, 100, 120):
                trace.append(
                    {
                        "tick": i,
                        "baseline": a[0].tolist(),
                        "other": b[0].tolist(),
                        "max_arm_rad": float((a[:, :5] - b[:, :5]).abs().max()),
                    }
                )
        print("arm difference", trace[-1]["max_arm_rad"], flush=True)
        brain = initialize()[0]
        events = []
        rgb = top.permute(2, 0, 1)[None].float() / 255
        for i in range(900):
            event, g, brain, _ = net.brain(cmd, rgb, brain)
            if event.item():
                events.append((i, EVENTS[int(event)], int(g[:, :4].argmax())))
                if len(events) == 4:
                    break
        print(events, flush=True)
        assert [x[1] for x in events] == ["start", "retry", "retry", "skip"]
        assert events[0][2] == events[1][2] == events[2][2] != events[3][2]
        return {"operators": operators, "static_scene": events, "intervention": trace}
    finally:
        env.close()
        other.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weight", type=Path)
    p.add_argument("log", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--export", type=Path)
    p.add_argument("--adapted", action="store_true")
    a = p.parse_args()
    report = audit(a.weight, a.log, a.export, a.adapted)
    a.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
