"""Pretrain a world model offline on DINO-WM's PushT release:

    export DATASET_DIR=/path/to/data      # the folder holding pusht_noise/
    python scripts/pretrain_dynamics.py                                 # state MLP
    python scripts/pretrain_dynamics.py --config-name pretrain_jepa     # JEPA, from frames

Configs: configs/pretrain_dynamics.yaml and configs/pretrain_jepa.yaml. The JEPA run
decodes the videos into a frame cache (dataset.cache_dir) the first time.
"""

import os
# Set before anything imports JAX.
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

import hydra
from hydra.utils import get_class, instantiate
from omegaconf import DictConfig, open_dict

from hrl.algo.jepa_dynamics import JEPADynamics
from hrl.trainer.offline_dynamics import OfflineDynamicsTrainer, dataset_module
from hrl.trainer.offline_jepa import OfflineJEPATrainer


@hydra.main(config_path="../configs", config_name="pretrain_dynamics", version_base="1.3")
def main(cfg: DictConfig):
    # The model's widths follow the dataset's layout and are written into the config,
    # so combined.yaml records them. One model input is a chunk of `frameskip` actions.
    data = dataset_module(cfg.dataset)
    if getattr(data, "IMAGE_OBSERVATIONS", False):
        return pretrain_jepa(cfg, data)
    cfg.dynamics.obs_dim = len(data.FEATURE_NAMES)
    cfg.dynamics.act_dim = data.ACTION_DIM * cfg.dataset.frameskip
    if cfg.dynamics.angle_pairs is None:
        cfg.dynamics.angle_pairs = [list(pair) for pair in data.ANGLE_PAIRS]
    with open_dict(cfg):
        # Checked when VALP-WM loads the model.
        cfg.dataset.feature_version = data.FEATURE_VERSION
    algo = instantiate(cfg.dynamics)

    trainer = OfflineDynamicsTrainer(algo, cfg)
    trainer.train(resume_path=cfg.resume_path, resume_step=cfg.resume_step)


def pretrain_jepa(cfg: DictConfig, data):
    """The JEPA world model on an image dataset (configs/pretrain_jepa.yaml)."""
    if not issubclass(get_class(cfg.dynamics._target_), JEPADynamics):
        raise ValueError(
            f"dataset.format {cfg.dataset.format!r} holds images, which only the JEPA model "
            f"reads; got dynamics {cfg.dynamics._target_}. Use --config-name pretrain_jepa.")
    cfg.dynamics.act_dim = data.ACTION_DIM * cfg.dataset.frameskip
    algo = instantiate(cfg.dynamics)
    trainer = OfflineJEPATrainer(algo, cfg)
    trainer.train(resume_path=cfg.resume_path, resume_step=cfg.resume_step)


if __name__ == "__main__":
    main()
