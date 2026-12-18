from __future__ import annotations

import pathlib

import numpy as np
import torch

from snake.games.snake.snake_game import SnakeGame, get_next_head
from snake.ml_agent.agent import (
    NumpyPolicy,
    load_policy,
    reset_loaded_policy,
    snake_ml_agent_move,
)
from snake.ml_agent.env import build_observation, get_action_mask
from snake.ml_agent.model import SnakeActorCritic, weight_stats
from snake.ml_agent.train import (
    TrainConfig,
    export_numpy_weights,
    save_checkpoint,
    train_ppo,
)


def test_actor_critic_respects_action_mask_and_is_finite() -> None:
    model = SnakeActorCritic()
    game = SnakeGame()
    game.initialize_game()
    grid, scalars, gather_idx = build_observation(game)
    mask = get_action_mask(game)

    g_t = torch.from_numpy(grid).unsqueeze(0)
    s_t = torch.from_numpy(scalars).unsqueeze(0)
    ga_t = torch.from_numpy(gather_idx).unsqueeze(0)
    m_t = torch.from_numpy(mask).unsqueeze(0)

    for _ in range(20):
        action, logp, entropy, value = model.get_action_and_value(g_t, s_t, ga_t, m_t)
        assert bool(mask[int(action.item())])
        assert torch.isfinite(logp).all()
        assert torch.isfinite(entropy).all()
        assert torch.isfinite(value).all()

    stats = weight_stats(model)
    assert stats["all_finite"] == 1.0
    assert stats["weight_l2_norm"] > 0.0
    assert stats["weight_max_abs"] < 5.0


def test_short_ppo_training_keeps_weights_stable(tmp_path: pathlib.Path) -> None:
    ckpt = tmp_path / "test_policy.checkpoint"
    hist = tmp_path / "test_history.json"
    cfg = TrainConfig(
        total_timesteps=512,
        num_envs=8,
        num_steps=32,
        num_minibatches=4,
        update_epochs=2,
        eval_interval=2,
        eval_episodes=4,
        num_threads=2,
        seed=123,
        checkpoint_path=str(ckpt),
        history_path=str(hist),
    )
    summary = train_ppo(cfg)
    assert ckpt.exists()
    assert (tmp_path / "policy_weights.npz").exists()
    assert hist.exists()
    assert summary["final_weight_stats"]["all_finite"] == 1.0
    assert summary["final_weight_stats"]["weight_max_abs"] < 5.0

    for rec in summary["history"]:
        assert rec["all_finite"] == 1.0
        assert np.isfinite(rec["weight_l2_norm"])
        assert np.isfinite(rec["grad_norm"])


def test_numpy_policy_matches_pytorch_and_returns_safe_direction(tmp_path: pathlib.Path) -> None:
    ckpt = tmp_path / "policy.checkpoint"
    npz = tmp_path / "policy_weights.npz"
    model = SnakeActorCritic()
    model.eval()
    save_checkpoint(ckpt, model, {"mean_length": 10.0}, global_step=100, weights_path=npz)

    np_policy = load_policy(npz)
    assert isinstance(np_policy, NumpyPolicy)

    game = SnakeGame()
    game.initialize_game()
    grid, scalars, gather_idx = build_observation(game)
    with torch.no_grad():
        pt_logits, _ = model(
            torch.from_numpy(grid).unsqueeze(0),
            torch.from_numpy(scalars).unsqueeze(0),
            torch.from_numpy(gather_idx).unsqueeze(0),
        )
    np_logits = np_policy.predict_logits(grid, scalars, gather_idx)
    np.testing.assert_allclose(np_logits, pt_logits[0].numpy(), atol=1e-5)

    reset_loaded_policy()
    head = game.snake_head
    assert head is not None
    direction = snake_ml_agent_move(game)
    assert direction is not None
    assert game.is_safe(get_next_head(head, direction))


def test_saved_weights_match_checkpoint_and_are_playable(tmp_path: pathlib.Path) -> None:
    ckpt_path = pathlib.Path(__file__).parent / "policy.checkpoint"
    npz_path = pathlib.Path(__file__).parent / "policy_weights.npz"
    assert ckpt_path.exists()
    assert npz_path.exists()

    payload = torch.load(ckpt_path, map_location="cpu")
    model = SnakeActorCritic(**payload["model_config"])
    model.load_state_dict(payload["state_dict"])
    model.eval()
    stats = weight_stats(model)
    assert stats["all_finite"] == 1.0
    assert stats["weight_max_abs"] < 5.0
    assert stats["weight_l2_norm"] < 100.0

    # Verify exported .npz matches checkpoint weights
    re_exported = tmp_path / "check.npz"
    export_numpy_weights(model, re_exported)
    with np.load(npz_path) as saved, np.load(re_exported) as fresh:
        assert set(saved.files) == set(fresh.files)
        for key in saved.files:
            np.testing.assert_allclose(saved[key], fresh[key], atol=1e-6)

    reset_loaded_policy()
    game = SnakeGame()
    game.initialize_game()
    for _ in range(50):
        if game.game_over:
            break
        direction = snake_ml_agent_move(game)
        if direction is not None:
            game.set_next_direction(direction)
        game.update_game()
    assert len(game.snake) >= 3
