from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from snake.const import HEIGHT, WIDTH
from snake.ml_agent.env import (
    NUM_ACTIONS,
    NUM_GATHER_CELLS,
    NUM_GRID_CHANNELS,
    NUM_SCALAR_FEATURES,
)


def _ortho_init(module: nn.Module, gain: float = math.sqrt(2.0)) -> nn.Module:
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.constant_(module.bias, 0.0)
    return module


def _circular_horizontal_pad(x: torch.Tensor) -> torch.Tensor:
    """Wrap width edges (x=0 <-> x=WIDTH-1) using fast contiguous cat."""
    return torch.cat([x[:, :, :, -1:], x, x[:, :, :, :1]], dim=3)


class SnakeActorCritic(nn.Module):
    """Circular-horizontal Residual CNN with head/neighbor action-aligned readout."""

    def __init__(
        self,
        in_channels: int = NUM_GRID_CHANNELS,
        scalar_dim: int = NUM_SCALAR_FEATURES,
        num_actions: int = NUM_ACTIONS,
        conv_channels: int = 32,
        proj_channels: int = 8,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.config: dict[str, int] = {
            "in_channels": in_channels,
            "scalar_dim": scalar_dim,
            "num_actions": num_actions,
            "conv_channels": conv_channels,
            "proj_channels": proj_channels,
            "hidden_dim": hidden_dim,
        }
        self.conv_channels = conv_channels
        self.num_actions = num_actions

        # Circular horizontal wrap + zero vertical padding=(1, 0)
        self.conv1 = _ortho_init(
            nn.Conv2d(in_channels, conv_channels, kernel_size=3, padding=(1, 0))
        )
        self.conv2 = _ortho_init(
            nn.Conv2d(conv_channels, conv_channels, kernel_size=3, padding=(1, 0))
        )
        self.conv3 = _ortho_init(
            nn.Conv2d(conv_channels, conv_channels, kernel_size=3, padding=(1, 0))
        )
        # Compact 1x1 projection preserves full (HEIGHT, WIDTH) spatial context
        self.proj = _ortho_init(nn.Conv2d(conv_channels, proj_channels, kernel_size=1))

        # Global board + head-neighborhood summary
        global_dim = proj_channels * HEIGHT * WIDTH + NUM_GATHER_CELLS * conv_channels + scalar_dim
        self.global_fc = nn.Sequential(
            _ortho_init(nn.Linear(global_dim, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )

        # Shared translation/portal-invariant per-action policy scorer:
        # scores each action a from [global_ctx, h_head, h_nbr[a], action_local_scalars[a]]
        action_in_dim = hidden_dim + 2 * conv_channels + 3
        self.action_scorer = nn.Sequential(
            _ortho_init(nn.Linear(action_in_dim, hidden_dim // 2)),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            _ortho_init(nn.Linear(hidden_dim // 2, 1), gain=0.01),
        )

        # Value head from global context
        self.value_head = nn.Sequential(
            _ortho_init(nn.Linear(hidden_dim, hidden_dim // 2)),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            _ortho_init(nn.Linear(hidden_dim // 2, 1), gain=1.0),
        )

    def forward(
        self,
        grid: torch.Tensor,
        scalars: torch.Tensor,
        gather_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = grid.shape[0]
        h = F.relu(self.conv1(_circular_horizontal_pad(grid)))
        h = F.relu(self.conv2(_circular_horizontal_pad(h)) + h)
        h = F.relu(self.conv3(_circular_horizontal_pad(h)) + h)

        # Gather conv features at [head, next(UP), next(DOWN), next(LEFT), next(RIGHT)]
        # natively following horizontal wrap-around and portal jumps.
        h_flat = h.flatten(start_dim=2)  # (B, C, H*W)
        idx_exp = gather_idx.unsqueeze(1).expand(-1, self.conv_channels, -1)  # (B, C, 5)
        gathered = h_flat.gather(2, idx_exp).transpose(1, 2)  # (B, 5, C)
        h_head = gathered[:, 0, :]  # (B, C)
        h_nbrs = gathered[:, 1:, :]  # (B, 4, C)

        proj_flat = F.relu(self.proj(h)).flatten(start_dim=1)
        global_in = torch.cat([proj_flat, gathered.reshape(batch_size, -1), scalars], dim=1)
        global_ctx: torch.Tensor = self.global_fc(global_in)  # (B, hidden_dim)

        # Build per-action local features: (food_delta, tail_delta, open_exits) for each a in 0..3
        action_local = torch.stack(
            [scalars[:, 5:9], scalars[:, 9:13], scalars[:, 13:17]], dim=-1
        )  # (B, 4, 3)

        ctx_exp = global_ctx.unsqueeze(1).expand(-1, self.num_actions, -1)
        head_exp = h_head.unsqueeze(1).expand(-1, self.num_actions, -1)
        action_in = torch.cat([ctx_exp, head_exp, h_nbrs, action_local], dim=-1)
        logits: torch.Tensor = self.action_scorer(action_in).squeeze(-1)  # (B, 4)

        value: torch.Tensor = self.value_head(global_ctx).squeeze(-1)  # (B,)
        return logits, value

    def get_value(
        self,
        grid: torch.Tensor,
        scalars: torch.Tensor,
        gather_idx: torch.Tensor,
    ) -> torch.Tensor:
        _, value = self.forward(grid, scalars, gather_idx)
        return value

    def get_action_and_value(
        self,
        grid: torch.Tensor,
        scalars: torch.Tensor,
        gather_idx: torch.Tensor,
        action_mask: torch.Tensor,
        action: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value = self.forward(grid, scalars, gather_idx)
        masked_logits = logits.masked_fill(~action_mask, -1e9)
        dist = Categorical(logits=masked_logits)
        if action is None:
            if deterministic:
                action = masked_logits.argmax(dim=-1)
            else:
                action = dist.sample()
        log_prob: torch.Tensor = dist.log_prob(action)
        entropy: torch.Tensor = dist.entropy()
        return action, log_prob, entropy, value


def weight_stats(model: nn.Module) -> dict[str, float]:
    """Compute weight stability metrics (L2 norm, max abs weight, finiteness)."""
    sq_norm = 0.0
    max_abs = 0.0
    has_nonfinite = False
    for param in model.parameters():
        data = param.detach()
        if not torch.isfinite(data).all():
            has_nonfinite = True
        sq_norm += float(data.pow(2).sum().item())
        p_max = float(data.abs().max().item())
        if p_max > max_abs:
            max_abs = p_max
    return {
        "weight_l2_norm": math.sqrt(sq_norm),
        "weight_max_abs": max_abs,
        "all_finite": 0.0 if has_nonfinite else 1.0,
    }
