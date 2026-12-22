<div align="center">

# Planning with Value-Aware Learned Goals for Hierarchical Reinforcement Learning

**ICLR 2027**

[M. Okan Araz](https://okanaraz.github.io)<sup>1,2,\*</sup> · [Haldun Balim](https://haldunbalim.github.io)<sup>1,\*,†</sup> · [Na Li](https://nali.seas.harvard.edu)<sup>1</sup>

<sup>1</sup>Harvard University · <sup>2</sup>EPFL

<sup>\*</sup>Equal contribution · <sup>†</sup>Corresponding author

[Paper](https://arxiv.org/abs/2612.31641) · [Project page](https://okanaraz.github.io/VALP/) · [Models](https://huggingface.co/okanaraz/VALP) · [BibTeX](#citation)

<a href="https://okanaraz.github.io/VALP/"><img src="assets/valp-overview.gif" alt="How VALP plans: a high-level policy picks a displacement in a value-aware goal space, and an iCEM planner reaches it through a learned latent world model, replanning every step" width="100%"></a>

</div>

Value-Aware Latent-Space Planning (VALP) is a hierarchical reinforcement learning framework
without a learned low-level policy. VALP learns a compact, value-aware latent space in which a
high-level policy specifies temporally extended goals, and a model-predictive planner reaches
each goal by planning primitive actions through a learned latent world model, replanning at
every step. Coupling value-based representation learning with model-based planning separates
learning what to aim for from how to get there.

This branch has VALP on the ant mazes (AntMaze, AntFourRooms, AntPush, AntFall) and the
goal-representation transfer experiments. Car parking is on the
[`carpark`](../../tree/carpark) branch and PushT on [`pusht`](../../tree/pusht).

## Installation

The ant tasks run on old `gym`, `mujoco-py` and MuJoCo 2.0, which `pip` alone cannot build. The
setup script fetches MuJoCo 2.0, builds `mujoco-py` and installs this repo into a conda env:

```bash
scripts/setup_env.sh
conda activate valp
```

## Training

```bash
python scripts/train.py                                  # AntMaze (U-maze), dense reward
python scripts/train.py env_name=AntPush-v1 reward_type=sparse
python scripts/train.py env_name=AntFall-v1 image_input=True
```

Settings in `configs/config.yaml` and `configs/algo/valp.yaml` (with an `algo.` prefix, e.g.
`algo.horizon=15`) can be overridden on the command line in the same way, for example `seed=0`,
`total_steps=1000000` or `use_wandb=False`. Every evaluation is run on the training goal
distribution and on the map's fixed goal. The paper's main results use the fixed goal
(`eval/success_rate_fixed`); the random-goal rate (`eval/success_rate`) is also reported in its
appendix.

To reproduce the paper's experiments (benchmarks, transfer, and the horizon and goal-dimension
ablations), run them by name from `experiments/paper.txt`:

```bash
python scripts/paper.py list
python scripts/paper.py run maze-large-valp --seed 0
python scripts/paper.py run rumaze-valp --seed 0         # transfer from maze-dense-valp's run
```

## Trained models

Trained models are on the Hugging Face Hub at
[okanaraz/VALP](https://huggingface.co/okanaraz/VALP): `antmaze`, `antfourrooms`, `antpush` and
`antfall` with dense, sparse, image and large settings, the horizon and goal-dimension ablations
on Large AntMaze, and the two transfer models, each with a checkpoint every 1M environment
steps. The model card describes the files and how to load them.

## Repository structure

```
configs/          config.yaml (run and environment settings) and algo/valp.yaml
hrl/algo/         VALP and its iCEM planner (valp.py), high level (latent_sac.py), transfer
hrl/envs/         the ant mazes and their Gymnasium adapter (maze.py)
hrl/trainer/      off-policy training loop and evaluation
hrl/utils/        replay buffers and vector-env helpers
scripts/          train.py, paper.py (paper experiments), setup_env.sh
```

The environment code in `hrl/envs/` is adapted from
[LESSON](https://github.com/SiyuanLee/LESSON) (`goal_env/mujoco`), itself based on rllab's maze
environments.

## Citation

```bibtex
@inproceedings{araz2027valp,
  title     = {Planning with Value-Aware Learned Goals for Hierarchical Reinforcement Learning},
  author    = {Araz, M. Okan and Balim, Haldun and Li, Na},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```
