"""Run one of the paper's PushT experiments (``experiments/paper.txt``) by name.

    python scripts/paper.py list
    python scripts/paper.py cmd pusht-state-valp --seed 0     # print the command
    python scripts/paper.py run wm-state                      # pretrain a world model
    python scripts/paper.py run pusht-state-valp_wm --seed 0  # plans in wm-state's

Every run writes to ``<out>/<name>-s<seed>`` (default ``outputs/paper``) and is named
``<name>-s<seed>`` in wandb. ``@<key>=<name>`` points <key> at the world model that
``run <name>`` writes; ``--wm DIR`` points it anywhere else, e.g. at a downloaded
pretrained world model.

Anything after ``--`` is appended to the hydra overrides.
"""

import argparse
import os
import os.path as op
import shlex
import subprocess
import sys

REPO = op.dirname(op.dirname(op.abspath(__file__)))
TABLE = op.join(REPO, "experiments", "paper.txt")


def load():
    rows = {}
    with open(TABLE) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                name, config, algo, overrides = line.split("|", 3)
                rows[name] = (config, algo, overrides.split())
    return rows


def command(name, seed, out, wm=None, extra=()):
    rows = load()
    if name not in rows:
        sys.exit(f"unknown experiment {name!r}; `python scripts/paper.py list` shows them")
    config, algo, overrides = rows[name]
    pretrain = config.startswith("pretrain")
    args = ["--config-name", config] + ([f"algo={algo}"] if algo else [])
    for ov in overrides:
        if ov.startswith("@"):
            key, src_name = ov[1:].split("=", 1)
            src = wm or op.join(out, f"{src_name}-s0")
            if not op.isdir(op.join(src, "checkpoints")):
                sys.exit(f"{name} plans in {src}, which has no checkpoints/. Run "
                         f"{src_name!r} first, or pass --wm <run dir>.")
            args.append(f"{key}={op.abspath(src)}")
        else:
            args.append(ov)
    run = f"{name}-s{seed}"
    args += [f"seed={seed}", f"output_dir={op.abspath(op.join(out, run))}",
             f"wandb_run_name={run}"]
    script = "pretrain_dynamics.py" if pretrain else "train.py"
    return [sys.executable, op.join(REPO, "scripts", script), *args, *extra]


def main():
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=("list", "cmd", "run"))
    p.add_argument("name", nargs="?")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=op.join(REPO, "outputs", "paper"))
    p.add_argument("--wm", default=None, help="the pretrained world model run to plan in")
    a = p.parse_args(argv)
    if a.action == "list":
        for name, (config, algo, ov) in load().items():
            print(f"{name:22s} {config:18s} {algo or '-':15s} {' '.join(ov)}")
        return
    if not a.name:
        p.error("name is required")
    cmd = command(a.name, a.seed, a.out, a.wm, extra)
    if a.action == "cmd":
        print(shlex.join(cmd))
        return
    os.makedirs(a.out, exist_ok=True)
    sys.exit(subprocess.call(cmd, cwd=REPO))


if __name__ == "__main__":
    main()
