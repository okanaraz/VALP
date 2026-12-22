"""The goal-representation transfer targets: two mazes with the start and goal moved.

    AntRUMaze-v1      the U-maze (AntMaze1-v1) with start and goal swapped, 500 steps
    AntRFourRooms-v1  the four-room maze (AntMaze-v1) with the start and goal rooms
                      exchanged, 1000 steps

Both are built by the same ``MazeEnv`` and ``GoalWrapper`` as the other tasks.
"""

from __future__ import annotations

import contextlib
import importlib
from typing import Any, Dict, Iterator, List, Tuple, Union

__all__ = [
    "RU_MAZE",
    "R_FOUR_ROOMS",
    "S_MAZE_TASKS",
    "construct_maze_with",
    "create_s_maze_env",
    "is_s_maze_task",
    "s_maze_registrations",
]

RU_MAZE: List[List[Union[str, int]]] = [
    [1, 1, 1, 1, 1],
    [1, "g", 0, 0, 1],
    [1, 1, 1, 0, 1],
    [1, "r", 0, 0, 1],
    [1, 1, 1, 1, 1],
]

R_FOUR_ROOMS: List[List[Union[str, int]]] = [
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, "g", 0, 0, 0, 1, 0, 0, 0, 0, 1],
    [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
    [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
    [1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1],
    [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
    [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
    [1, 0, 0, 0, 0, 0, 0, 0, "r", 0, 1],
    [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
]

#: ``task -> (maze_id, map, max_episode_steps)``.
S_MAZE_TASKS: Dict[str, Tuple[str, List[List[Union[str, int]]], int]] = {
    "AntRUMaze": ("RUMaze", RU_MAZE, 500),
    "AntRFourRooms": ("RFourRooms", R_FOUR_ROOMS, 1000),
}


def is_s_maze_task(task) -> bool:
    return str(task) in S_MAZE_TASKS


def s_maze_registrations() -> Iterator[Tuple[str, Dict[str, Any]]]:
    """``(env_id, spec)`` for each task and its ``...Test`` companion."""
    for task, (_maze_id, _structure, horizon) in S_MAZE_TASKS.items():
        for test in ("", "Test"):
            yield f"{task}{test}-v1", {
                "task": task,
                "test": test,
                "fix_goal": bool(test),
                "max_episode_steps": horizon,
            }


@contextlib.contextmanager
def construct_maze_with(maze_id: str, structure):
    """Make ``construct_maze(maze_id)`` return ``structure`` for the duration."""
    utils = importlib.import_module("hrl.envs.maze_env_utils")
    released = utils.construct_maze
    target, rows = str(maze_id), [list(row) for row in structure]

    def construct_maze(maze_id: str = "Maze"):
        if maze_id == target:
            return [list(row) for row in rows]
        return released(maze_id=maze_id)

    utils.construct_maze = construct_maze
    try:
        yield
    finally:
        utils.construct_maze = released


def create_s_maze_env(*, env_name, top_down_view=False, maze_size_scaling=4,
                      fix_goal=True, test=None):
    """``create_maze_env`` for one of this module's tasks."""
    module = importlib.import_module("hrl.envs.create_maze_env")
    maze_id, structure, _horizon = S_MAZE_TASKS[str(env_name)]
    with construct_maze_with(maze_id, structure):
        return module.create_maze_env(
            f"Ant{maze_id}", top_down_view=top_down_view,
            maze_size_scaling=maze_size_scaling, fix_goal=fix_goal, test=test)
