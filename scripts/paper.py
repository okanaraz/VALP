"""Run one of the paper's experiments (``experiments/paper.txt``) by name.

    python scripts/paper.py list
    python scripts/paper.py cmd maze-dense-valp --seed 0          # print the command
    python scripts/paper.py run maze-dense-valp --seed 0          # run it here
    python scripts/paper.py run rumaze-valp --seed 0              # transfer: needs the
                                                                 # source run's 5M ckpt

Every run writes to ``<out>/<name>-s<seed>`` (default ``outputs/paper``), checkpoints
every 1M steps and is named ``<name>-s<seed>`` in wandb. A transfer experiment
(``@source=<name>``) loads the 5M checkpoint of ``<out>/<source>-s<seed>``, i.e. the
source experiment run with the same seed; ``--source DIR`` points it anywhere else.

Anything after ``--`` is appended to the hydra overrides, e.g.
``python scripts/paper.py run maze-dense-valp --seed 1 -- use_wandb=False``.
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
            if not line or line.startswith("#"):
                continue
            name, algo, overrides = line.split("|", 2)
            rows[name] = (algo, overrides.split())
    return rows


def command(name, seed, out, source=None, extra=()):
    rows = load()
    if name not in rows:
        sys.exit(f"unknown experiment {name!r}; `python scripts/paper.py list` shows them")
    algo, overrides = rows[name]
    args = [f"algo={algo}"]
    for ov in overrides:
        if ov.startswith("@source="):
            src = source or op.join(out, f"{ov.split('=', 1)[1]}-s{seed}")
            if not op.isdir(op.join(src, "checkpoints")):
                sys.exit(f"{name} transfers from {src}, which has no checkpoints/. Run "
                         f"{ov.split('=', 1)[1]!r} with --seed {seed} first, or pass "
                         f"--source <run dir>.")
            args.append(f"algo.transfer_checkpoint_path={op.abspath(src)}")
        else:
            args.append(ov)
    run = f"{name}-s{seed}"
    args += [f"seed={seed}", f"output_dir={op.abspath(op.join(out, run))}",
             "save_every_n_step=1_000_000", f"wandb_run_name={run}", *extra]
    return [sys.executable, op.join(REPO, "scripts", "train.py"), *args]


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
    p.add_argument("--source", default=None,
                   help="transfer only: the source run directory to load")
    a = p.parse_args(argv)
    if a.action == "list":
        for name, (algo, ov) in load().items():
            print(f"{name:26s} {algo:8s} {' '.join(ov)}")
        return
    if not a.name:
        p.error("name is required")
    cmd = command(a.name, a.seed, a.out, a.source, extra)
    if a.action == "cmd":
        print(shlex.join(cmd))
        return
    os.makedirs(a.out, exist_ok=True)
    sys.exit(subprocess.call(cmd, cwd=REPO))


if __name__ == "__main__":
    main()
