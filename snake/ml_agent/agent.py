from __future__ import annotations

import pathlib

import numpy as np

from snake.const import DIRECTIONS, HEIGHT, WIDTH
from snake.games.snake import snake_game
from snake.ml_agent.env import build_observation, get_action_mask
from snake.types import Direction

_WEIGHTS_FILENAME = "policy_weights.npz"
_LAYER_NORM_EPS = 1e-5


def _layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    out: np.ndarray = ((x - mean) / np.sqrt(var + _LAYER_NORM_EPS)) * weight + bias
    return out


def _conv3x3_circular_h(x: np.ndarray, weight_mat: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """3x3 Conv2d with circular horizontal wrap and zero vertical padding (single sample)."""
    c_in, h, w = x.shape
    padded = np.zeros((c_in, h + 2, w + 2), dtype=np.float32)
    padded[:, 1:-1, 1:-1] = x
    padded[:, 1:-1, 0] = x[:, :, -1]
    padded[:, 1:-1, -1] = x[:, :, 0]

    # Build (c_in * 9, h * w) im2col matrix via 9 contiguous slices
    cols = np.empty((c_in, 9, h, w), dtype=np.float32)
    k = 0
    for dy in range(3):
        y_end = dy + h
        for dx in range(3):
            x_end = dx + w
            cols[:, k, :, :] = padded[:, dy:y_end, dx:x_end]
            k += 1
    col_mat = cols.reshape(c_in * 9, h * w)
    out: np.ndarray = (weight_mat @ col_mat + bias[:, None]).reshape(weight_mat.shape[0], h, w)
    return out


class NumpyPolicy:
    """Pure-NumPy inference engine for SnakeActorCritic (zero PyTorch runtime dependency)."""

    def __init__(self, weights: dict[str, np.ndarray]) -> None:
        self.conv1_w = (
            weights["conv1.weight"].astype(np.float32).reshape(weights["conv1.weight"].shape[0], -1)
        )
        self.conv1_b = weights["conv1.bias"].astype(np.float32)
        self.conv2_w = (
            weights["conv2.weight"].astype(np.float32).reshape(weights["conv2.weight"].shape[0], -1)
        )
        self.conv2_b = weights["conv2.bias"].astype(np.float32)
        self.conv3_w = (
            weights["conv3.weight"].astype(np.float32).reshape(weights["conv3.weight"].shape[0], -1)
        )
        self.conv3_b = weights["conv3.bias"].astype(np.float32)
        self.proj_w = (
            weights["proj.weight"].astype(np.float32).reshape(weights["proj.weight"].shape[0], -1)
        )
        self.proj_b = weights["proj.bias"].astype(np.float32)

        self.gfc_w_t = np.ascontiguousarray(weights["global_fc.0.weight"].astype(np.float32).T)
        self.gfc_b = weights["global_fc.0.bias"].astype(np.float32)
        self.gfc_ln_w = weights["global_fc.1.weight"].astype(np.float32)
        self.gfc_ln_b = weights["global_fc.1.bias"].astype(np.float32)

        self.act0_w_t = np.ascontiguousarray(weights["action_scorer.0.weight"].astype(np.float32).T)
        self.act0_b = weights["action_scorer.0.bias"].astype(np.float32)
        self.act1_w = weights["action_scorer.1.weight"].astype(np.float32)
        self.act1_b = weights["action_scorer.1.bias"].astype(np.float32)
        self.act3_w_t = np.ascontiguousarray(weights["action_scorer.3.weight"].astype(np.float32).T)
        self.act3_b = weights["action_scorer.3.bias"].astype(np.float32)

        self.conv_channels = int(self.conv3_b.shape[0])
        self.hidden_dim = int(self.gfc_b.shape[0])
        self.num_actions = len(DIRECTIONS)

    @classmethod
    def from_npz(cls, path: pathlib.Path | str) -> NumpyPolicy:
        with np.load(path) as data:
            weights = {k: data[k] for k in data.files}
        return cls(weights)

    def predict_logits(
        self, grid: np.ndarray, scalars: np.ndarray, gather_idx: np.ndarray
    ) -> np.ndarray:
        h = np.maximum(0.0, _conv3x3_circular_h(grid, self.conv1_w, self.conv1_b))
        h = np.maximum(0.0, _conv3x3_circular_h(h, self.conv2_w, self.conv2_b) + h)
        h = np.maximum(0.0, _conv3x3_circular_h(h, self.conv3_w, self.conv3_b) + h)

        h_flat = h.reshape(self.conv_channels, HEIGHT * WIDTH)
        gathered = h_flat[:, gather_idx].T  # (5, C)
        h_head = gathered[0]  # (C,)
        h_nbrs = gathered[1:]  # (4, C)

        proj_flat = np.maximum(0.0, self.proj_w @ h_flat + self.proj_b[:, None]).reshape(-1)
        global_in = np.concatenate([proj_flat, gathered.reshape(-1), scalars])
        global_ctx = np.maximum(
            0.0,
            _layer_norm(global_in @ self.gfc_w_t + self.gfc_b, self.gfc_ln_w, self.gfc_ln_b),
        )

        action_local = np.stack([scalars[5:9], scalars[9:13], scalars[13:17]], axis=-1)
        ctx_exp = np.broadcast_to(global_ctx, (self.num_actions, self.hidden_dim))
        head_exp = np.broadcast_to(h_head, (self.num_actions, self.conv_channels))
        action_in = np.concatenate([ctx_exp, head_exp, h_nbrs, action_local], axis=-1)

        act_h = np.maximum(
            0.0,
            _layer_norm(action_in @ self.act0_w_t + self.act0_b, self.act1_w, self.act1_b),
        )
        logits: np.ndarray = (act_h @ self.act3_w_t + self.act3_b).squeeze(-1)
        return logits


_policy: NumpyPolicy | None = None


def _find_weights_path() -> pathlib.Path:
    candidates = [
        pathlib.Path(__file__).parent / _WEIGHTS_FILENAME,
        pathlib.Path(__file__).parent.parent.parent / _WEIGHTS_FILENAME,
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Trained weights '{_WEIGHTS_FILENAME}' not found in {[str(p) for p in candidates]}"
    )


def load_policy(weights_path: pathlib.Path | str | None = None) -> NumpyPolicy:
    """Load the trained pure-NumPy Snake policy from an .npz weights archive."""
    global _policy

    if weights_path is None and _policy is not None:
        return _policy

    resolved = pathlib.Path(weights_path) if weights_path is not None else _find_weights_path()
    policy = NumpyPolicy.from_npz(resolved)
    if weights_path is None:
        _policy = policy
    return policy


def reset_loaded_policy() -> None:
    """Clear the cached global policy instance."""
    global _policy
    _policy = None


def snake_ml_agent_move(game: snake_game.SnakeGame) -> Direction | None:
    """Select the next safe direction for SnakeGame using the trained Masked PPO policy."""
    head = game.snake_head
    if head is None:
        return None

    policy = load_policy()
    grid, scalars, gather_idx = build_observation(game)
    action_mask = get_action_mask(game)

    logits = policy.predict_logits(grid, scalars, gather_idx)
    masked_logits = np.where(action_mask, logits, -1e9)

    for action_idx in np.argsort(masked_logits)[::-1]:
        direction = DIRECTIONS[int(action_idx)]
        next_head = snake_game.get_next_head(head, direction)
        if game.is_safe(next_head):
            return direction

    return None
