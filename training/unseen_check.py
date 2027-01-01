"""Re-integrate all physical actions and audit a prefix from the real camera loop."""

import argparse
import json
from pathlib import Path

from evaluate import write
from library_series import REGISTERED
from training.kit_verify import verify
from verify_neural import repredict

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--ticks", type=int, default=128)
    parser.add_argument("--episode", type=int, default=0)
    args = parser.parse_args()
    plan = json.loads((args.folder / "plan.json").read_text())
    if plan["distribution"] not in REGISTERED:
        raise ValueError("use a reference-policy evaluation series")
    verify(args.folder, args.weights)
    audit = repredict(args.folder, plan, args.weights, args.ticks, episode=args.episode)
    write(args.folder / "control.json", audit)
    print("Network outputs reproduced", audit["predictions"], flush=True)
