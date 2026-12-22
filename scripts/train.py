import os
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

from hrl import *
import hydra
from omegaconf import DictConfig, OmegaConf
from hydra.utils import instantiate

import gymnasium as gym

from hrl.envs.carpark import car_env_kwargs, register_car_envs


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig):
    register_car_envs()
    # One env, for the observation and action spaces.
    env = gym.make(cfg.env_name, **car_env_kwargs(cfg))
    algo_cfg = OmegaConf.merge(cfg.algo, {
        "obs_dim": env.observation_space["observation"].shape[-1],
        "act_dim": env.action_space.shape[-1],
    })
    algo = instantiate(algo_cfg)
    algo._configure_action_bounds_from_env(env)
    env.close()

    trainer = OffPolicyTrainer(algo, cfg)
    # `resume_path` is the output directory of a run to resume; `resume_step` picks its
    # checkpoint (null: the latest).
    trainer.train(resume_path=cfg.resume_path, resume_step=cfg.resume_step)


if __name__ == "__main__":
    main()
