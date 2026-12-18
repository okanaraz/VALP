import os
# Set before `from hrl import *`, which imports JAX.
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

from hrl import *
import hydra
from omegaconf import DictConfig, OmegaConf
from hydra.utils import instantiate
import gymnasium as gym
from gymnasium.vector.vector_env import AutoresetMode
from hrl.utils.misc import pusht_env_kwargs, register_pusht_envs
from gymnasium.spaces import Dict

@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig):
    register_pusht_envs()
    # An env read for its observation and action spaces, then closed.
    env = gym.make_vec(cfg.env_name, num_envs=cfg.n_train_envs, vectorization_mode="sync",
                       **pusht_env_kwargs(cfg),
                       vector_kwargs={'autoreset_mode': AutoresetMode.DISABLED})
    is_goal_dict = type(env.observation_space) is Dict
    algo_overrides = {
        "obs_dim": env.observation_space["observation"].shape[-1]
        if is_goal_dict
        else env.observation_space.shape[-1],
        "act_dim": env.action_space.shape[-1],
    }
    # The task goal's width comes from the env unless algo.goal_dim is set.
    if (is_goal_dict and "goal_dim" in cfg.algo and cfg.algo.goal_dim is None
            and "desired_goal" in env.observation_space.spaces):
        algo_overrides["goal_dim"] = env.observation_space["desired_goal"].shape[-1]
    algo_cfg = OmegaConf.merge(cfg.algo, algo_overrides)
    algo = instantiate(algo_cfg)
    env.close()

    trainer = OffPolicyTrainer(algo, cfg)
    # resume_path: a run directory to continue; resume_step: its checkpoint (null:
    # the latest).
    trainer.train(resume_path=cfg.resume_path, resume_step=cfg.resume_step)


if __name__ == "__main__":
    main()
