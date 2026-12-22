import os
# Set before JAX is imported: leave GPU memory for MuJoCo's render contexts.
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

from hrl import *
import hydra
from omegaconf import DictConfig, OmegaConf
from hydra.utils import instantiate
from gymnasium.vector.vector_env import AutoresetMode
from gymnasium.spaces import Dict

from hrl.envs.maze import is_maze_env, make_maze_vec, register_maze_envs


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig):
    register_maze_envs()
    if not is_maze_env(cfg.env_name):
        raise ValueError(
            f"{cfg.env_name!r} is not one of the environment ids; see "
            f"hrl/envs/maze.py (AntMaze1-v1, AntMaze-v1, AntPush-v1, AntFall-v1, "
            f"AntRUMaze-v1, AntRFourRooms-v1, ...).")
    # Read the observation and action sizes off a single env.
    env = make_maze_vec(cfg, cfg.env_name, num_envs=1, vector_kwargs={
                                'autoreset_mode': AutoresetMode.DISABLED})

    algo_cfg = OmegaConf.merge(cfg.algo,
        {
            "obs_dim": env.observation_space["observation"].shape[-1]
            if type(env.observation_space) is Dict
            else env.observation_space.shape[-1],
            "act_dim": env.action_space.shape[-1],
        },)
    algo = instantiate(algo_cfg)
    env.close()

    trainer = OffPolicyTrainer(algo, cfg)
    trainer.train(
        resume_path=cfg.resume_path,   # run directory to continue; null starts a new run
        resume_step=cfg.resume_step    # checkpoint step to resume from; null = the latest
    )


if __name__ == "__main__":
    main()
