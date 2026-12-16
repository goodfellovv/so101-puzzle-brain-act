import numpy as np
import torch
from torch.nn import functional as F

from brain_act.spatial import Spatial, U, sample
from brain_act.vision import axes


def read(w, dev=False):
    xx = []
    yy = []
    dd = []
    scale, bias = w["projection"]
    for i in range(10 if dev else 80):
        f = np.load(
            f"data/top/{i + 6}.npz" if dev else f"data/hierarchy/top{i:03d}.npz"
        )
        rgb = f["rgb"]
        for j, (x, y, _, _, angle) in enumerate(f["labels"]):
            anchor = w["centers"][4 * int(f["cluster"]) + j] * scale + bias
            delta = np.array([x, y]) * scale + bias - anchor
            offset = (float(w["radius"]) + axes(angle) @ delta) / np.cos(angle)
            dd.append((offset[:, None] + U * np.tan(angle)).flatten())
            xx.append(sample(rgb, anchor))
            yy.append([*delta, angle])
    return (
        torch.stack(xx),
        torch.tensor(yy, dtype=torch.float32),
        torch.tensor(np.array(dd), dtype=torch.float32),
    )


def main():
    torch.manual_seed(89002)
    w = dict(np.load("checkpoints/T10.npz"))
    x, y, d = read(w)
    val, target, _ = read(w, True)
    net = Spatial()
    opt = torch.optim.AdamW(net.conv.parameters(), lr=0.009)
    for it in range(350):
        idx = torch.randint(0, len(x), (12,))
        _m, l = net(x[idx])
        distance = net.grid[None, :] - d[idx].reshape(-1, 1)
        prob = (-0.5 * (distance / 0.54) ** 2).softmax(-1)
        loss = F.cross_entropy(l, prob)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (it + 1) % 50 == 0:
            with torch.no_grad():
                X = torch.cat([net(batch)[0] for batch in x.split(16)]) - 31.0
                X = torch.cat((X, torch.ones_like(X[:, :1])), 1)
                coef = torch.linalg.solve(
                    X.T @ X + torch.eye(X.shape[1]) * 10.0, X.T @ y
                )
                net.read.weight.copy_(coef[:-1].T)
                net.read.bias.copy_(coef[-1])
                error = net.predict(val) - target
                mm = (error[:, :2].norm(dim=1) / w["projection"][0, 0] * 1000).numpy()
                deg = error[:, 2].abs().rad2deg().numpy()
                stats = np.percentile(np.stack([mm, deg]), [50, 95, 100], axis=1)
                print(it + 1, "mm/deg median p95 max", stats)
                if (stats[1] <= [0.30, 0.85]).all():
                    break
    torch.save(net.state_dict(), "checkpoints/V02.pt")


if __name__ == "__main__":
    main()


def registration():
    from brain_act.vision import fit

    w = dict(np.load("checkpoints/T10.npz"))
    scale, bias = w["projection"]
    errors = []
    for i in range(6, 16):
        f = np.load(f"data/top/{i}.npz")
        for j, (x, y, _, _, angle) in enumerate(f["labels"]):
            anchor = w["centers"][4 * int(f["cluster"]) + j] * scale + bias
            p, a = fit(f["rgb"], anchor, scale[0] * 0.02)
            errors.append(
                [
                    1000 * np.linalg.norm((p - bias) / scale - [x, y]),
                    abs(np.rad2deg(a - angle)),
                ]
            )
    print("mm/deg median p95 max", np.percentile(errors, [50, 95, 100], axis=0))
