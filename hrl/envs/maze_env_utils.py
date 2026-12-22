"""Maze layouts and geometry helpers. Adapted from rllab's maze_env_utils.py."""


class Move(object):
    XY = 14  # AntPush's block: slides in x and y
    YZ = 16  # AntFall's block: slides in y and drops in z


def can_move_x(movable):
    return movable in [Move.XY]


def can_move_y(movable):
    return movable in [Move.XY, Move.YZ]


def can_move_z(movable):
    return movable in [Move.YZ]


def can_move(movable):
    return can_move_x(movable) or can_move_y(movable) or can_move_z(movable)


def construct_maze(maze_id='Maze'):
    """The maps: ``1`` wall, ``0`` free, ``-1`` chasm, ``'r'`` start, ``'g'`` goal.

    ``hrl.envs.s_maze`` adds the transfer layouts on top of these.
    """
    if maze_id == 'Maze':
        structure = [
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
            [1, 0, 'r', 0, 0, 1, 0, 0, 0, 0, 1],
            [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
            [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
            [1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1],
            [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
            [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
            [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
            [1, 0, 0, 0, 0, 1, 0, 0, 0, 'g', 1],
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        ]
    elif maze_id == 'Maze1':
        structure = [
            [1, 1, 1, 1, 1],
            [1, 'r', 0, 0, 1],
            [1, 1, 1, 0, 1],
            [1, 'g', 0, 0, 1],
            [1, 1, 1, 1, 1],
        ]
    elif maze_id == 'Push':
        structure = [
            [1, 1, 1, 1, 1],
            [1, 0, 'r', 1, 1],
            [1, 0, Move.XY, 0, 1],
            [1, 1, 'g', 1, 1],
            [1, 1, 1, 1, 1],
        ]
    elif maze_id == 'Fall':
        structure = [
            [1, 1, 1, 1],
            [1, 'r', 0, 1],
            [1, 0, Move.YZ, 1],
            [1, -1, -1, 1],
            [1, 'g', 0, 1],
            [1, 1, 1, 1],
        ]
    else:
        raise NotImplementedError('The provided MazeId %s is not recognized' % maze_id)

    return structure
