"""Distill two movement heads for regrasp decisions away from the board."""

import torch

from brain_act.skill_act import BLOCK, SkillACT


def distill(features, target):
    w = torch.linalg.pinv(features, rtol=1e-12) @ target
    residual = float((features @ w - target).abs().max())
    if residual > 1e-7:
        raise ValueError(f"Inaccurate ACT fit ({residual})")
    return w


@torch.inference_mode()
def main():
    bundle = torch.load("checkpoints/S11.pt", mmap=True, weights_only=True)
    state = bundle["model"]

    def existing(i, name):
        net = SkillACT(i).double().eval()
        prefix = name + "."
        net.load_state_dict(
            {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
        )
        return net

    turn = existing(1, "turn")
    place = existing(2, "place")
    goals = torch.cartesian_prod(torch.tensor([0, 1, 2, 16, 17, 18]), torch.arange(3))
    z = turn.decode(goals)
    w = turn.control.weight
    horizon = BLOCK * turn.steps
    raw = (z @ w.transpose(0, 1).flatten(1)).reshape(len(goals), horizon, -1)
    # Learn from raw teacher outputs before the final base rotation. Only the
    # first turn starts at the centre. Repeated turns start near the station.
    y = torch.zeros_like(raw)
    y[:9, :288] = raw[:9, :288]
    y[:9, 288:291] = raw[:9, 287:288]
    y[9:, 4:267] = raw[9:, 25:288]
    y[9:, 267:270] = raw[9:, 287:288]
    # The last pose of each regrasp type is insensitive to the incoming roll.
    teacher = turn(goals, torch.zeros(len(goals), 1, dtype=torch.float64))
    late = teacher[:, 287:316].reshape(6, 3, 29, 6)
    endpoint = late.mean(0)
    print("between-mode dispersion", float((late - endpoint).abs().max()))
    start = endpoint[goals[9:, 0] - 16, 0]
    target = raw[9:, 24].reshape(9, 6, -1)
    prior = torch.zeros_like(target)
    prior[:, :, 0] = start
    for i, t in enumerate([0.15625, 0.5, 0.84375, 1.0]):
        y[9:, i] = torch.lerp(prior, target, t).flatten(1)
    length = torch.tensor([291.0] * 9 + [270.0] * 9, dtype=torch.float64)
    state["turn.duration.weight"] = distill(z[:, 0], length[:, None]).T.contiguous()
    fitted = distill(z.flatten(0, 1), y.reshape(len(goals) * turn.steps, -1))
    state["turn.control.weight"] = (
        fitted.reshape(w.shape[1], w.shape[0], w.shape[2]).transpose(0, 1).contiguous()
    )
    destinations = torch.cartesian_prod(
        torch.arange(4), torch.arange(3), torch.arange(3)
    )
    target = endpoint[destinations[:, 1], 1:].flatten(1)
    state["place.approach.weight"] = distill(
        place.decode(destinations)[:, 0], target
    ).T.contiguous()
    print(
        "turn lengths",
        length.unique().tolist(),
        "extra place steps",
        target.size(1) // 6,
    )
    torch.save(bundle, "checkpoints/S12.pt")


if __name__ == "__main__":
    main()
