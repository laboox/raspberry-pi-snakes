from __future__ import annotations

import random

import numpy as np

from snake import led_map_v2 as led_map
from snake.const import DIRECTIONS, DOWN, LEFT, RIGHT, UP, WIDTH
from snake.games.snake.snake_game import SnakeGame
from snake.ml_agent.env import (
    DIST_TABLE,
    NUM_GATHER_CELLS,
    NUM_GRID_CHANNELS,
    NUM_PLAYABLE,
    NUM_SCALAR_FEATURES,
    FastSnakeEnv,
    RewardConfig,
    VecSnakeEnv,
    build_observation,
    get_action_mask,
)
from snake.types import Point


def _sync_env_from_game(env: FastSnakeEnv, game: SnakeGame) -> None:
    """Copy exact state from a SnakeGame into a FastSnakeEnv."""
    env.snake.clear()
    env.snake_set.clear()
    for p in game.snake:
        env.snake.append((p.x, p.y))
        env.snake_set.add((p.x, p.y))
    env.food = (game.food.x, game.food.y) if game.food is not None else None
    env.dir_idx = DIRECTIONS.index(game.direction)
    env.game_over = game.game_over
    env.steps = 0
    env.steps_since_food = 0


def test_fast_env_matches_snake_game_across_random_trajectories() -> None:
    rng = random.Random(123)
    env = FastSnakeEnv(
        reward_config=RewardConfig(min_starvation_steps=10_000),
        seed=99,
    )
    game = SnakeGame()

    for _ in range(30):
        game.initialize_game()
        _sync_env_from_game(env, game)

        for _ in range(200):
            # Sync observations & masks
            g_grid, g_scalars, g_gather = build_observation(game)
            e_grid = np.zeros_like(g_grid)
            e_scalars = np.zeros_like(g_scalars)
            e_gather = np.zeros_like(g_gather)
            env.fill_obs(e_grid, e_scalars, e_gather)
            np.testing.assert_allclose(g_grid, e_grid, atol=1e-6)
            np.testing.assert_allclose(g_scalars, e_scalars, atol=1e-6)
            np.testing.assert_array_equal(g_gather, e_gather)

            g_mask = get_action_mask(game)
            e_mask = np.zeros_like(g_mask)
            env.fill_action_mask(e_mask)
            np.testing.assert_array_equal(g_mask, e_mask)

            # Pick a valid action (avoids stochastic wall-bounce RNG mismatch)
            valid_actions = np.flatnonzero(g_mask).tolist()
            action = rng.choice(valid_actions)

            prev_len = len(game.snake)
            game.set_next_direction(DIRECTIONS[action])
            game.update_game()
            _, terminated, _, _ = env.step(action)

            assert env.game_over == game.game_over
            assert terminated == game.game_over
            if game.game_over:
                break

            assert list(env.snake) == [(p.x, p.y) for p in game.snake]
            assert DIRECTIONS[env.dir_idx] == game.direction

            # Re-sync randomly placed food after eating
            if len(game.snake) > prev_len and game.food is not None:
                env.food = (game.food.x, game.food.y)


def test_portals_and_horizontal_wrap_match_snake_game() -> None:
    game = SnakeGame()
    env = FastSnakeEnv(reward_config=RewardConfig(min_starvation_steps=10_000), seed=0)

    # Test horizontal wrap RIGHT from x = WIDTH - 1 -> 0
    game.initialize_game()
    game.snake = [Point(WIDTH - 1, 5), Point(WIDTH - 2, 5), Point(WIDTH - 3, 5)]
    game.direction = RIGHT
    game.food = Point(5, 5)
    _sync_env_from_game(env, game)

    right_idx = DIRECTIONS.index(RIGHT)
    game.set_next_direction(RIGHT)
    game.update_game()
    env.step(right_idx)
    assert list(env.snake) == [(p.x, p.y) for p in game.snake]
    assert env.snake[0] == (0, 5)

    # Test horizontal wrap LEFT from x = 0 -> WIDTH - 1
    game.snake = [Point(0, 5), Point(1, 5), Point(2, 5)]
    game.direction = LEFT
    game.food = Point(5, 5)
    _sync_env_from_game(env, game)

    left_idx = DIRECTIONS.index(LEFT)
    game.set_next_direction(LEFT)
    game.update_game()
    env.step(left_idx)
    assert list(env.snake) == [(p.x, p.y) for p in game.snake]
    assert env.snake[0] == (WIDTH - 1, 5)

    # Test every portal with UP direction -> teleports and flips direction to DOWN
    up_idx = DIRECTIONS.index(UP)
    for src, dst in led_map.PORTALS.items():
        game.initialize_game()
        # Place body below portal so UP is legal
        game.snake = [Point(src[0], src[1]), Point(src[0], src[1] + 1), Point(src[0], src[1] + 2)]
        game.direction = UP
        game.food = Point(6, 6)
        _sync_env_from_game(env, game)

        game.set_next_direction(UP)
        game.update_game()
        env.step(up_idx)

        assert not game.game_over
        assert not env.game_over
        assert env.snake[0] == dst
        assert list(env.snake) == [(p.x, p.y) for p in game.snake]
        assert game.direction == DOWN
        assert DIRECTIONS[env.dir_idx] == DOWN


def test_static_distance_table_and_vec_env() -> None:
    assert NUM_PLAYABLE == 102
    assert DIST_TABLE.shape == (102, 102)
    assert np.all(DIST_TABLE >= 0)
    assert np.all(DIST_TABLE < 102)  # All playable cells are mutually reachable
    np.testing.assert_allclose(np.diag(DIST_TABLE), 0.0)

    vec = VecSnakeEnv(num_envs=8, seed=7)
    grids, scalars, gathers, masks = vec.reset()
    assert grids.shape == (8, NUM_GRID_CHANNELS, 10, 14)
    assert scalars.shape == (8, NUM_SCALAR_FEATURES)
    assert gathers.shape == (8, NUM_GATHER_CELLS)
    assert masks.shape == (8, 4)

    for _ in range(50):
        actions = np.array([int(np.flatnonzero(m)[0]) for m in masks], dtype=np.int64)
        grids, scalars, gathers, masks, rewards, dones, _ = vec.step(actions)
        assert np.all(np.isfinite(grids))
        assert np.all(np.isfinite(scalars))
        assert np.all(np.isfinite(rewards))
        assert np.all(masks.any(axis=1))
