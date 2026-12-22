"""The goal wrapper and the env factory."""

from collections import OrderedDict
import gym
import numpy as np
from gym import Wrapper

from .ant_maze_env import AntMazeEnv


class GoalWrapper(Wrapper):
    def __init__(self, env, maze_size_scaling, fix_goal=True, top_down=False, test=None):
        super(GoalWrapper, self).__init__(env)
        ob_space = env.observation_space
        self.maze_size_scaling = maze_size_scaling

        row_num, col_num = len(self.env.MAZE_STRUCTURE), len(self.env.MAZE_STRUCTURE[0])
        contain_r = [1 if "r" in row else 0 for row in self.env.MAZE_STRUCTURE]
        row_r = contain_r.index(1)
        col_r = self.env.MAZE_STRUCTURE[row_r].index("r")
        y_low = (0.5 - row_r) * self.maze_size_scaling
        x_low = (0.5 - col_r) * self.maze_size_scaling
        y_high = (row_num - 1.5 - row_r) * self.maze_size_scaling
        x_high = (col_num - 1.5 - col_r) * self.maze_size_scaling
        self.maze_low = maze_low = np.array([x_low, y_low],
                            dtype=ob_space.dtype)
        self.maze_high = maze_high = np.array([x_high, y_high],
                             dtype=ob_space.dtype)

        goal_low, goal_high = maze_low, maze_high

        self.goal_space = gym.spaces.Box(low=goal_low, high=goal_high)

        if self.env._maze_id == "Fall":
            self.goal_dim = 3
        else:
            self.goal_dim = goal_low.size
        self.distance_threshold = 1.5

        self.observation_space = gym.spaces.Dict(OrderedDict({
            'observation': ob_space,
            'desired_goal': self.goal_space,
            'achieved_goal': self.goal_space,
        }))

        # fix goal: a `...Test` env resets on the map's 'g'
        self.fix_goal = fix_goal
        contain_g = [1 if "g" in row else 0 for row in self.env.MAZE_STRUCTURE]
        if 1 in contain_g and self.fix_goal and test == "Test":
            row = contain_g.index(1)
            col = self.env.MAZE_STRUCTURE[row].index("g")
            y = (row - row_r) * self.maze_size_scaling
            x = (col - col_r) * self.maze_size_scaling
            self.fix_goal_xy = np.array([x, y])
            if env._maze_id == "Fall":
                self.fix_goal_xy = np.concatenate((self.fix_goal_xy, [self.maze_size_scaling * 0.5 + 0.5]))
        self.reward_type = "dense"

        self.top_down = top_down

    def step(self, action):
        observation, reward, _, info = self.env.step(action)
        out = {'observation': observation,
               'desired_goal': self.goal,
               'achieved_goal': observation[..., :self.goal_dim]}
        distance = np.linalg.norm(observation[..., :self.goal_dim] - self.goal[..., :self.goal_dim], axis=-1)
        info['is_success'] = done = (distance < self.distance_threshold)
        if self.reward_type == "sparse":
            reward = -(distance > self.distance_threshold).astype(np.float32)
        else:
            reward = -distance * 0.1
        if self.top_down:
            mask = np.array([0.0] * 2 + [1.0] * (out['observation'].shape[0] - 2))
            out['observation'] = out['observation'] * mask
        return out, reward, done, info

    def reset(self):
        if self.fix_goal:
            self.goal = self.fix_goal_xy
        else:
            self.goal = self.goal_space.sample()
            if self.env._maze_id == "Push":
                while (self.env.old_invalid_goal(self.goal[:2])):
                    self.goal = self.goal_space.sample()
            else:
                while (self.env.invalid_goal(self.goal[:2])):
                    self.goal = self.goal_space.sample()
            if self.env._maze_id == "Fall":
                self.goal = np.concatenate((self.goal, [self.maze_size_scaling * 0.5 + 0.5]))
        observation = self.env.reset()

        out = {'observation': observation, 'desired_goal': self.goal}
        out['achieved_goal'] = observation[..., :self.goal_dim]
        if self.top_down:
            mask = np.array([0.0] * 2 + [1.0] * (out['observation'].shape[0] - 2))
            out['observation'] = out['observation'] * mask
        return out


def create_maze_env(env_name, top_down_view=False, maze_size_scaling=4, fix_goal=True,
                    test=None):
    """An ``Ant<maze_id>`` task (``AntMaze1``, ``AntPush``, ...) with the goal wrapper."""
    if not env_name.startswith('Ant'):
        raise ValueError('unknown env %s' % env_name)
    gym_env = AntMazeEnv(maze_id=env_name[3:], top_down_view=top_down_view,
                         maze_size_scaling=maze_size_scaling)
    return GoalWrapper(gym_env, maze_size_scaling, fix_goal=fix_goal,
                       top_down=top_down_view, test=test)
