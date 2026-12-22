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

This branch has VALP and VALP-WM on PushT, from state and from pixels. VALP learns its latent
world model online; VALP-WM plans in a world model pretrained offline on DINO-WM's PushT data
and kept frozen. The ant experiments are on [`main`](../../tree/main) and car parking on
[`carpark`](../../tree/carpark).

## Installation

```bash
pip install -r requirements.txt
pip install -e .
```

The RL runs need no data. Pretraining a world model needs DINO-WM's PushT release
([osf.io/bmw48](https://osf.io/bmw48), the `pusht_noise` folder):

```bash
export DATASET_DIR=/path/to/dino_wm        # contains pusht_noise/
```

## Training

The defaults are the paper's settings: 1M environment steps, and success is the block within
10 px and 10° of the target, or 95% of the target area covered.

```bash
python scripts/train.py algo=valp                    # VALP from state
python scripts/train.py algo=valp_pixels             # VALP from pixels

python scripts/pretrain_dynamics.py output_dir=outputs/wm-state
python scripts/train.py algo=valp_wm algo.state_dynamics_path=outputs/wm-state

python scripts/pretrain_dynamics.py --config-name pretrain_jepa output_dir=outputs/wm-jepa
python scripts/train.py algo=valp_wm_pixels algo.jepa_dynamics_path=outputs/wm-jepa
```

Settings in `configs/` can be overridden on the command line in the same way (`--config-name`
has to come first). Evaluation runs on gym-pusht's fixed target and logs `eval/success_rate`.

The paper's JEPA world model (`wm-jepa`) was trained with an auxiliary linear state-prediction
loss (`state_weight`, `state_pred_weight` 1); the config default is 0. The paper's runs are
listed in `experiments/paper.txt` and run by name:

```bash
python scripts/paper.py list
python scripts/paper.py run pusht-state-valp --seed 0
python scripts/paper.py run wm-state                       # then pusht-state-valp_wm plans in it
python scripts/paper.py run pusht-state-valp_wm --seed 0
```

## Trained models

Trained models are on the Hugging Face Hub at
[okanaraz/VALP](https://huggingface.co/okanaraz/VALP): `pusht-state`, `pusht-image`,
`pusht-state-wm` and `pusht-image-wm`, each with a checkpoint every 200k environment steps, and
the two pretrained world models, which can stand in for pretraining:

```bash
hf download okanaraz/VALP --include "pretrained_world_models/*" --local-dir hf
python scripts/paper.py run pusht-state-valp_wm --seed 0 --wm hf/pretrained_world_models/pusht-state-dynamics
python scripts/paper.py run pusht-pixels-valp_wm --seed 0 --wm hf/pretrained_world_models/pusht-jepa
```

## Repository structure

```
configs/          config.yaml (RL), pretrain_dynamics.yaml / pretrain_jepa.yaml, algo/,
                  dynamics/ and dataset/
hrl/algo/         VALP (valp.py), its high levels and the state and JEPA world models
hrl/envs/         PushTGoal-v0 (pusht.py) and the frozen JEPA encoding of frames
hrl/trainer/      RL training loop and the world-model pretraining loops
hrl/utils/        replay buffers (incl. the pixel frame ring) and the PushT datasets
scripts/          train.py, pretrain_dynamics.py, paper.py (paper experiments)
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
