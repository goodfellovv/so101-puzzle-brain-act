"""Bundle only the inference parameters. No training checkpoints are read on deployment."""

import torch

from brain_act.vla import VLA


def weights(name):
    return torch.load(
        f"checkpoints/{name}.pt", map_location="cpu", weights_only=True, mmap=True
    )


def build():
    old = weights("H15")
    data = weights("L01")
    model = VLA(data["config"], data["tokenizer"])
    model.language.load_state_dict(data.pop("language"), assign=True)
    for name in ["eyes", "pick", "turn", "place", "gate", "match"]:
        prefix = ("brain." if name in ("gate", "match") else "") + name + "."
        params = {k[len(prefix) :]: v for k, v in old.items() if k.startswith(prefix)}
        getattr(model, name).load_state_dict(params, assign=True)
    params = weights("C02")
    params.update({"motor." + key: value for key, value in weights("C07").items()})
    model.reason.load_state_dict(params, assign=True)
    model.orientation.load_state_dict(weights("V01"), assign=True)
    model.progress.load_state_dict(weights("C01"), assign=True)
    torch.save(dict(**data, model=model.state_dict()), "checkpoints/VLA2.pt")


if __name__ == "__main__":
    build()
