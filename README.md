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

This branch has VALP on the car-parking task (`CarParkFinalRaster-v0`): a kinematic-bicycle car
starts at rest on a start pad at one end of a 30 x 10 m arena and has to reach a sampled parking
pose (position within 1 m, heading within 0.25 rad).
The ant experiments are on [`main`](../../tree/main) and PushT on [`pusht`](../../tree/pusht).

## Installation

```bash
pip install -r requirements.txt
pip install -e .
```

## Training

The defaults are the paper's run (horizon 10, a 5-dimensional goal space, 1 m position
tolerance, 5M steps):

```bash
python scripts/train.py
python scripts/train.py seed=1 use_wandb=False
```

Settings in `configs/config.yaml` and `configs/algo/valp.yaml` (with an `algo.` prefix, e.g.
`algo.horizon=15`) can be overridden on the command line in the same way. Training uses the
dense reward; evaluation is scored sparse on goals at the far end of the corridor, and
`eval/success_rate` is the number the paper reports.

## Trained models

The paper's model is `carparking` on the Hugging Face Hub at
[okanaraz/VALP](https://huggingface.co/okanaraz/VALP), with a checkpoint every 1M environment
steps. The model card describes the files and how to load them.

## Repository structure

```
configs/          config.yaml (run and car-parking settings) and algo/valp.yaml
hrl/algo/         VALP: iCEM planner (valp.py) and high level (latent_sac.py)
hrl/envs/         the car-parking env (car_park_final.py) and its OpenCV renderer
hrl/trainer/      off-policy training loop and evaluation
hrl/utils/        replay buffers and vector-env helpers
scripts/train.py  training entry point
```

## Citation

```bibtex
@inproceedings{araz2027valp,
  title     = {Planning with Value-Aware Learned Goals for Hierarchical Reinforcement Learning},
  author    = {Araz, M. Okan and Balim, Haldun and Li, Na},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```
