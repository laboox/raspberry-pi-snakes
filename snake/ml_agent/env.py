from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

from snake import led_map_v2 as led_map
from snake.const import DIRECTIONS, DOWN, HEIGHT, UP, WIDTH
from snake.games.snake import snake_game
from snake.games.snake.const import INITIAL_SNAKE_LENGTH
from snake.types import Direction, Point

NUM_ACTIONS = len(DIRECTIONS)
NUM_GRID_CHANNELS = 10
NUM_SCALAR_FEATURES = 17
NUM_GATHER_CELLS = 5  # [head, next(UP), next(DOWN), next(LEFT), next(RIGHT)]

UP_IDX = DIRECTIONS.index(UP)
DOWN_IDX = DIRECTIONS.index(DOWN)
OPPOSITE_ACTION: tuple[int, int, int, int] = (1, 0, 3, 2)
DIRECTION_TO_IDX: dict[Direction, int] = {d: i for i, d in enumerate(DIRECTIONS)}


def _build_static_tables() -> tuple[
    np.ndarray,
    np.ndarray,
    list[tuple[int, int]],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    blocked = np.zeros((HEIGHT, WIDTH), dtype=bool)
    portals = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
    playable: list[tuple[int, int]] = []
    cell_to_idx = np.full((HEIGHT, WIDTH), -1, dtype=np.int32)

    # Assign distinct non-zero pair IDs (0.25, 0.50, 0.75, 1.00) to the 4 portal pairs
    portal_pair_vals: dict[tuple[int, int], float] = {}
    pair_id = 0
    for src, dst in led_map.PORTALS.items():
        if src not in portal_pair_vals:
            pair_id += 1
            val = pair_id / 4.0
            portal_pair_vals[src] = val
            portal_pair_vals[dst] = val

    for y in range(HEIGHT):
        for x in range(WIDTH):
            if led_map.is_blocked(x, y):
                blocked[y, x] = True
            else:
                cell_to_idx[y, x] = len(playable)
                playable.append((x, y))
            if (x, y) in portal_pair_vals:
                portals[y, x] = portal_pair_vals[(x, y)]

    next_cell = np.zeros((HEIGHT, WIDTH, NUM_ACTIONS, 2), dtype=np.int32)
    portal_flip = np.zeros((HEIGHT, WIDTH, NUM_ACTIONS), dtype=bool)
    for y in range(HEIGHT):
        for x in range(WIDTH):
            head = Point(x, y)
            for a, direction in enumerate(DIRECTIONS):
                nh = snake_game.get_next_head(head, direction)
                nx = max(0, min(WIDTH - 1, nh.x))
                ny = max(0, min(HEIGHT - 1, nh.y))
                next_cell[y, x, a, 0] = nx
                next_cell[y, x, a, 1] = ny
                if (
                    direction == UP
                    and (x, y) in led_map.PORTALS
                    and (nh.x, nh.y) in led_map.PORTALS
                ):
                    portal_flip[y, x, a] = True

    # Exact all-pairs shortest path distances on the static playable graph
    # (accounting for horizontal wrap-around and portals).
    num_playable = len(playable)
    dist_table = np.full((num_playable, num_playable), num_playable, dtype=np.float32)
    for start_idx, (sx, sy) in enumerate(playable):
        dist_table[start_idx, start_idx] = 0.0
        queue: deque[tuple[int, int, int]] = deque([(sx, sy, 0)])
        visited = {(sx, sy)}
        while queue:
            cx, cy, dist = queue.popleft()
            for a in range(NUM_ACTIONS):
                nx = int(next_cell[cy, cx, a, 0])
                ny = int(next_cell[cy, cx, a, 1])
                if not blocked[ny, nx] and (nx, ny) not in visited:
                    visited.add((nx, ny))
                    nbr_idx = int(cell_to_idx[ny, nx])
                    dist_table[start_idx, nbr_idx] = float(dist + 1)
                    queue.append((nx, ny, dist + 1))

    # Precomputed normalized proximity grids: norm_dist_grids[target_idx, y, x] in [0, 1]
    # 1.0 at target, decaying linearly to 0.0 at max graph distance, 0.0 on blocked cells.
    max_dist = float(np.max(dist_table))
    norm_dist_grids = np.zeros((num_playable, HEIGHT, WIDTH), dtype=np.float32)
    for target_idx in range(num_playable):
        for cell_idx, (cx, cy) in enumerate(playable):
            norm_dist_grids[target_idx, cy, cx] = 1.0 - (
                dist_table[cell_idx, target_idx] / max_dist
            )

    return (
        blocked,
        portals,
        playable,
        cell_to_idx,
        next_cell,
        portal_flip,
        dist_table,
        norm_dist_grids,
    )


(
    BLOCKED_GRID,
    PORTAL_GRID,
    PLAYABLE_CELLS,
    CELL_TO_IDX,
    NEXT_CELL,
    PORTAL_FLIP,
    DIST_TABLE,
    NORM_DIST_GRIDS,
) = _build_static_tables()
BLOCKED_GRID_F32 = BLOCKED_GRID.astype(np.float32)
NUM_PLAYABLE = len(PLAYABLE_CELLS)


@dataclass(frozen=True)
class RewardConfig:
    food_reward: float = 1.0
    win_reward: float = 5.0
    death_penalty: float = -1.0
    starvation_penalty: float = -1.0
    step_penalty: float = -0.002
    distance_shaping_coef: float = 0.015
    gamma: float = 0.99
    min_starvation_steps: int = 120
    starvation_steps_per_segment: int = 3


def fill_observation(
    snake: list[tuple[int, int]] | deque[tuple[int, int]] | list[Point],
    snake_set: set[tuple[int, int]],
    food: tuple[int, int] | Point | None,
    dir_idx: int,
    grid_out: np.ndarray,
    scalars_out: np.ndarray,
    gather_out: np.ndarray,
) -> None:
    """Populate preallocated (10, H, W) grid, (17,) scalar, and (5,) gather arrays."""
    grid_out.fill(0.0)
    grid_out[6] = BLOCKED_GRID_F32
    grid_out[7] = PORTAL_GRID
    scalars_out.fill(0.0)
    gather_out.fill(0)

    snake_len = len(snake)
    food_idx = -1
    if food is not None:
        fx, fy = food[0], food[1]
        grid_out[5, fy, fx] = 1.0
        food_idx = int(CELL_TO_IDX[fy, fx])
        if food_idx >= 0:
            grid_out[8] = NORM_DIST_GRIDS[food_idx]

    if snake_len > 0:
        hx, hy = snake[0][0], snake[0][1]
        tx, ty = snake[-1][0], snake[-1][1]
        grid_out[0, hy, hx] = 1.0
        grid_out[1, ty, tx] = 1.0

        tail_idx = int(CELL_TO_IDX[ty, tx])
        if tail_idx >= 0:
            grid_out[9] = NORM_DIST_GRIDS[tail_idx]

        inv_len = 1.0 / snake_len
        inv_max = 1.0 / NUM_PLAYABLE
        for i, part in enumerate(snake):
            px, py = part[0], part[1]
            rem = float(snake_len - i)
            grid_out[2, py, px] = 1.0
            grid_out[3, py, px] = rem * inv_len
            grid_out[4, py, px] = rem * inv_max

        gather_out[0] = hy * WIDTH + hx
        head_idx = int(CELL_TO_IDX[hy, hx])
        h_food_d = (
            float(DIST_TABLE[head_idx, food_idx]) if (head_idx >= 0 and food_idx >= 0) else 0.0
        )
        h_tail_d = (
            float(DIST_TABLE[head_idx, tail_idx]) if (head_idx >= 0 and tail_idx >= 0) else 0.0
        )
        opp_idx = OPPOSITE_ACTION[dir_idx]

        for a in range(NUM_ACTIONS):
            nx = int(NEXT_CELL[hy, hx, a, 0])
            ny = int(NEXT_CELL[hy, hx, a, 1])
            gather_out[1 + a] = ny * WIDTH + nx

            if a == opp_idx or BLOCKED_GRID[ny, nx] or (nx, ny) in snake_set:
                scalars_out[5 + a] = -1.0
                scalars_out[9 + a] = -1.0
                scalars_out[13 + a] = 0.0
            else:
                n_idx = int(CELL_TO_IDX[ny, nx])
                if food_idx >= 0 and n_idx >= 0:
                    scalars_out[5 + a] = h_food_d - float(DIST_TABLE[n_idx, food_idx])
                if tail_idx >= 0 and n_idx >= 0:
                    scalars_out[9 + a] = h_tail_d - float(DIST_TABLE[n_idx, tail_idx])
                # Count immediate open exits from (nx, ny)
                open_exits = 0
                for a2 in range(NUM_ACTIONS):
                    nx2 = int(NEXT_CELL[ny, nx, a2, 0])
                    ny2 = int(NEXT_CELL[ny, nx, a2, 1])
                    if not BLOCKED_GRID[ny2, nx2] and (nx2, ny2) not in snake_set:
                        open_exits += 1
                scalars_out[13 + a] = open_exits / 4.0

    scalars_out[dir_idx] = 1.0
    scalars_out[4] = float(snake_len) / float(NUM_PLAYABLE)


def build_observation(game: snake_game.SnakeGame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build (grid, scalars, gather_idx) observation tensors directly from a SnakeGame."""
    grid = np.zeros((NUM_GRID_CHANNELS, HEIGHT, WIDTH), dtype=np.float32)
    scalars = np.zeros((NUM_SCALAR_FEATURES,), dtype=np.float32)
    gather_idx = np.zeros((NUM_GATHER_CELLS,), dtype=np.int64)
    dir_idx = DIRECTION_TO_IDX[game.direction]
    snake_set = {(p.x, p.y) for p in game.snake}
    fill_observation(game.snake, snake_set, game.food, dir_idx, grid, scalars, gather_idx)
    return grid, scalars, gather_idx


def get_action_mask(game: snake_game.SnakeGame) -> np.ndarray:
    """Return boolean mask of safe, non-reversing actions for a SnakeGame."""
    mask = np.zeros((NUM_ACTIONS,), dtype=bool)
    head = game.snake_head
    if head is None:
        mask[:] = True
        return mask

    cur_dir_idx = DIRECTION_TO_IDX[game.direction]
    opp_idx = OPPOSITE_ACTION[cur_dir_idx]
    snake_set = {(p.x, p.y) for p in game.snake}

    for a in range(NUM_ACTIONS):
        if a == opp_idx:
            continue
        nx = int(NEXT_CELL[head.y, head.x, a, 0])
        ny = int(NEXT_CELL[head.y, head.x, a, 1])
        if not BLOCKED_GRID[ny, nx] and (nx, ny) not in snake_set:
            mask[a] = True

    if not mask.any():
        mask[:] = True
    return mask


class FastSnakeEnv:
    """High-speed Snake environment matching SnakeGame mechanics bit-for-bit."""

    def __init__(
        self,
        reward_config: RewardConfig | None = None,
        seed: int | None = None,
    ) -> None:
        self.reward_config = reward_config or RewardConfig()
        self.rng = random.Random(seed)
        self.snake: deque[tuple[int, int]] = deque()
        self.snake_set: set[tuple[int, int]] = set()
        self.food: tuple[int, int] | None = None
        self.dir_idx: int = 3  # RIGHT
        self.game_over: bool = False
        self.won: bool = False
        self.steps: int = 0
        self.steps_since_food: int = 0
        self.reset()

    def reset(self) -> None:
        self.snake.clear()
        self.snake_set.clear()
        for i in range(INITIAL_SNAKE_LENGTH):
            pt = (WIDTH // 2 - i, HEIGHT // 2)
            self.snake.append(pt)
            self.snake_set.add(pt)
        self.dir_idx = 3  # RIGHT
        self.game_over = False
        self.won = False
        self.steps = 0
        self.steps_since_food = 0
        self._place_food()

    def _place_food(self) -> None:
        if len(self.snake_set) >= NUM_PLAYABLE:
            self.food = None
            return
        empty = [cell for cell in PLAYABLE_CELLS if cell not in self.snake_set]
        self.food = self.rng.choice(empty)

    def _dist_to_food(self) -> float:
        if self.food is None or not self.snake:
            return 0.0
        hx, hy = self.snake[0]
        fx, fy = self.food
        h_idx = int(CELL_TO_IDX[hy, hx])
        f_idx = int(CELL_TO_IDX[fy, fx])
        return float(DIST_TABLE[h_idx, f_idx])

    def fill_obs(
        self, grid_out: np.ndarray, scalars_out: np.ndarray, gather_out: np.ndarray
    ) -> None:
        fill_observation(
            self.snake, self.snake_set, self.food, self.dir_idx, grid_out, scalars_out, gather_out
        )

    def fill_action_mask(self, mask_out: np.ndarray) -> None:
        mask_out.fill(False)
        if not self.snake:
            mask_out[:] = True
            return
        hx, hy = self.snake[0]
        opp_idx = OPPOSITE_ACTION[self.dir_idx]
        for a in range(NUM_ACTIONS):
            if a == opp_idx:
                continue
            nx = int(NEXT_CELL[hy, hx, a, 0])
            ny = int(NEXT_CELL[hy, hx, a, 1])
            if not BLOCKED_GRID[ny, nx] and (nx, ny) not in self.snake_set:
                mask_out[a] = True
        if not mask_out.any():
            mask_out[:] = True

    def step(self, action: int) -> tuple[float, bool, bool, dict[str, Any]]:
        """Execute one environment step matching SnakeGame.set_next_direction + update_game."""
        if self.game_over:
            return 0.0, True, False, {"length": len(self.snake), "won": self.won}

        cfg = self.reward_config
        prev_dist = self._dist_to_food()

        # 1. set_next_direction: ignore 180-degree reversal
        if action != OPPOSITE_ACTION[self.dir_idx]:
            self.dir_idx = action

        # 2. update_game: wall auto-avoidance if next cell is blocked
        hx, hy = self.snake[0]
        new_dir = self.dir_idx
        nx = int(NEXT_CELL[hy, hx, new_dir, 0])
        ny = int(NEXT_CELL[hy, hx, new_dir, 1])

        if BLOCKED_GRID[ny, nx]:
            possible: list[int] = []
            for a in range(NUM_ACTIONS):
                if a == self.dir_idx:
                    continue
                ax = int(NEXT_CELL[hy, hx, a, 0])
                ay = int(NEXT_CELL[hy, hx, a, 1])
                if not BLOCKED_GRID[ay, ax] and (ax, ay) not in self.snake_set:
                    possible.append(a)
            if not possible:
                self.game_over = True
                return (
                    cfg.death_penalty,
                    True,
                    False,
                    {"length": len(self.snake), "steps": self.steps, "won": False},
                )
            new_dir = self.rng.choice(possible)
            nx = int(NEXT_CELL[hy, hx, new_dir, 0])
            ny = int(NEXT_CELL[hy, hx, new_dir, 1])

        self.dir_idx = new_dir
        if PORTAL_FLIP[hy, hx, self.dir_idx]:
            self.dir_idx = DOWN_IDX

        self.steps += 1

        # 3. Self-collision check (checked BEFORE tail pop, matching SnakeGame)
        if (nx, ny) in self.snake_set:
            self.game_over = True
            return (
                cfg.death_penalty,
                True,
                False,
                {"length": len(self.snake), "steps": self.steps, "won": False},
            )

        # 4. Advance head
        self.snake.appendleft((nx, ny))
        self.snake_set.add((nx, ny))

        # 5. Food check
        if self.food is not None and (nx, ny) == self.food:
            self.steps_since_food = 0
            if len(self.snake) >= NUM_PLAYABLE:
                self.food = None
                self.won = True
                self.game_over = True
                return (
                    cfg.food_reward + cfg.win_reward,
                    True,
                    False,
                    {"length": len(self.snake), "steps": self.steps, "won": True},
                )
            self._place_food()
            return (
                cfg.food_reward,
                False,
                False,
                {"length": len(self.snake), "steps": self.steps, "won": False},
            )

        # No food eaten -> pop tail
        tail = self.snake.pop()
        self.snake_set.remove(tail)
        self.steps_since_food += 1

        # 6. Starvation check to prevent infinite looping
        max_no_food = max(
            cfg.min_starvation_steps,
            cfg.starvation_steps_per_segment * len(self.snake),
        )
        if self.steps_since_food >= max_no_food:
            self.game_over = True
            return (
                cfg.starvation_penalty,
                True,
                True,
                {
                    "length": len(self.snake),
                    "steps": self.steps,
                    "won": False,
                    "starved": True,
                },
            )

        # 7. Potential-based distance shaping + tiny step penalty
        next_dist = self._dist_to_food()
        shaping = cfg.distance_shaping_coef * (cfg.gamma * (-next_dist) - (-prev_dist))
        reward = cfg.step_penalty + shaping
        return (
            reward,
            False,
            False,
            {"length": len(self.snake), "steps": self.steps, "won": False},
        )


class VecSnakeEnv:
    """Vectorized batch of FastSnakeEnv instances with auto-reset."""

    def __init__(
        self,
        num_envs: int,
        reward_config: RewardConfig | None = None,
        seed: int = 42,
    ) -> None:
        self.num_envs = num_envs
        self.envs = [
            FastSnakeEnv(reward_config=reward_config, seed=seed + i) for i in range(num_envs)
        ]
        self.grids = np.zeros((num_envs, NUM_GRID_CHANNELS, HEIGHT, WIDTH), dtype=np.float32)
        self.scalars = np.zeros((num_envs, NUM_SCALAR_FEATURES), dtype=np.float32)
        self.gathers = np.zeros((num_envs, NUM_GATHER_CELLS), dtype=np.int64)
        self.masks = np.zeros((num_envs, NUM_ACTIONS), dtype=bool)
        self.rewards = np.zeros((num_envs,), dtype=np.float32)
        self.dones = np.zeros((num_envs,), dtype=bool)
        self._refresh_all()

    def _refresh_all(self) -> None:
        for i, env in enumerate(self.envs):
            env.fill_obs(self.grids[i], self.scalars[i], self.gathers[i])
            env.fill_action_mask(self.masks[i])

    def reset(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        for env in self.envs:
            env.reset()
        self._refresh_all()
        return self.grids.copy(), self.scalars.copy(), self.gathers.copy(), self.masks.copy()

    def step(
        self, actions: np.ndarray
    ) -> tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]
    ]:
        finished_episodes: list[dict[str, Any]] = []
        for i, env in enumerate(self.envs):
            reward, terminated, truncated, info = env.step(int(actions[i]))
            done = terminated or truncated
            self.rewards[i] = reward
            self.dones[i] = done
            if done:
                finished_episodes.append(info)
                env.reset()
            env.fill_obs(self.grids[i], self.scalars[i], self.gathers[i])
            env.fill_action_mask(self.masks[i])
        return (
            self.grids.copy(),
            self.scalars.copy(),
            self.gathers.copy(),
            self.masks.copy(),
            self.rewards.copy(),
            self.dones.copy(),
            finished_episodes,
        )
