from __future__ import annotations

import argparse
import json
import pathlib
import random
import statistics
import time
from collections import deque
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from snake.const import DIRECTIONS, HEIGHT, WIDTH
from snake.games.snake.snake_game import SnakeGame
from snake.ml_agent.env import (
    NUM_ACTIONS,
    NUM_GATHER_CELLS,
    NUM_GRID_CHANNELS,
    NUM_SCALAR_FEATURES,
    RewardConfig,
    VecSnakeEnv,
    build_observation,
    get_action_mask,
)
from snake.ml_agent.model import SnakeActorCritic, weight_stats

DEFAULT_CHECKPOINT_PATH = pathlib.Path(__file__).parent / "policy.checkpoint"
DEFAULT_WEIGHTS_PATH = pathlib.Path(__file__).parent / "policy_weights.npz"
DEFAULT_HISTORY_PATH = pathlib.Path(__file__).parent / "training_history.json"


@dataclass
class TrainConfig:
    total_timesteps: int = 3_000_000
    num_envs: int = 64
    num_steps: int = 64
    num_minibatches: int = 8
    update_epochs: int = 3
    gamma: float = 0.992
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    vf_coef: float = 0.25
    death_penalty: float = -2.0
    ent_coef_start: float = 0.015
    ent_coef_end: float = 0.001
    lr_start: float = 5e-4
    lr_end: float = 3e-5
    weight_decay: float = 1e-4
    max_grad_norm: float = 1.0
    target_kl: float = 0.03
    conv_channels: int = 32
    proj_channels: int = 8
    hidden_dim: int = 256
    seed: int = 42
    eval_interval: int = 25
    eval_episodes: int = 100
    eval_max_steps: int = 4000
    num_threads: int = 8
    checkpoint_path: str = str(DEFAULT_CHECKPOINT_PATH)
    history_path: str = str(DEFAULT_HISTORY_PATH)
    resume_from: str | None = None


def evaluate_policy(
    model: SnakeActorCritic,
    device: torch.device,
    num_episodes: int = 100,
    max_steps: int = 4000,
    seed: int = 10_000,
) -> dict[str, float]:
    """Batched greedy masked evaluation on num_episodes real SnakeGame instances."""
    was_training = model.training
    model.eval()
    rng_state = random.getstate()
    random.seed(seed)

    games = [SnakeGame() for _ in range(num_episodes)]
    for g in games:
        g.initialize_game()

    active = list(range(num_episodes))
    steps_taken = [0] * num_episodes
    steps_since_food = [0] * num_episodes
    prev_lens = [len(g.snake) for g in games]

    with torch.no_grad():
        while active:
            n_act = len(active)
            grids = np.empty((n_act, NUM_GRID_CHANNELS, HEIGHT, WIDTH), dtype=np.float32)
            scalars = np.empty((n_act, NUM_SCALAR_FEATURES), dtype=np.float32)
            gathers = np.empty((n_act, NUM_GATHER_CELLS), dtype=np.int64)
            masks = np.empty((n_act, NUM_ACTIONS), dtype=bool)

            for k, idx in enumerate(active):
                g = games[idx]
                grids[k], scalars[k], gathers[k] = build_observation(g)
                masks[k] = get_action_mask(g)

            actions, _, _, _ = model.get_action_and_value(
                torch.from_numpy(grids).to(device),
                torch.from_numpy(scalars).to(device),
                torch.from_numpy(gathers).to(device),
                torch.from_numpy(masks).to(device),
                deterministic=True,
            )
            actions_np = actions.cpu().numpy()

            next_active: list[int] = []
            for k, idx in enumerate(active):
                g = games[idx]
                g.set_next_direction(DIRECTIONS[int(actions_np[k])])
                g.update_game()
                steps_taken[idx] += 1
                cur_len = len(g.snake)
                if cur_len > prev_lens[idx]:
                    prev_lens[idx] = cur_len
                    steps_since_food[idx] = 0
                else:
                    steps_since_food[idx] += 1
                starved = steps_since_food[idx] >= max(200, 4 * cur_len)
                if not g.game_over and steps_taken[idx] < max_steps and not starved:
                    next_active.append(idx)
            active = next_active

    lengths = [len(g.snake) for g in games]
    random.setstate(rng_state)
    if was_training:
        model.train()

    sorted_lens = sorted(lengths)
    n = len(sorted_lens)
    return {
        "mean_length": float(statistics.mean(lengths)),
        "std_length": float(statistics.stdev(lengths)) if n > 1 else 0.0,
        "median_length": float(statistics.median(lengths)),
        "min_length": float(sorted_lens[0]),
        "max_length": float(sorted_lens[-1]),
        "p25_length": float(sorted_lens[n // 4]),
        "p75_length": float(sorted_lens[(3 * n) // 4]),
        "mean_steps": float(statistics.mean(steps_taken)),
    }


def export_numpy_weights(model: SnakeActorCritic, path: str | pathlib.Path) -> None:
    """Export policy inference weights to a PyTorch-free compressed NumPy archive."""
    policy_tensors = {
        name: param.detach().cpu().numpy().astype(np.float32)
        for name, param in model.named_parameters()
        if not name.startswith("value_head.")
    }
    np.savez_compressed(path, **policy_tensors)


def save_checkpoint(
    path: str | pathlib.Path,
    model: SnakeActorCritic,
    eval_metrics: dict[str, float],
    global_step: int,
    weights_path: str | pathlib.Path | None = None,
) -> None:
    payload = {
        "architecture": "SnakeActorCritic",
        "model_config": model.config,
        "state_dict": model.state_dict(),
        "eval_metrics": eval_metrics,
        "global_step": global_step,
        "weight_stats": weight_stats(model),
    }
    torch.save(payload, path)
    npz_path = (
        pathlib.Path(weights_path)
        if weights_path is not None
        else pathlib.Path(path).with_name("policy_weights.npz")
    )
    export_numpy_weights(model, npz_path)


def train_ppo(config: TrainConfig) -> dict[str, Any]:
    """Train SnakeActorCritic using Masked PPO with stability monitoring."""
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if config.num_threads > 0:
        torch.set_num_threads(config.num_threads)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    reward_cfg = RewardConfig(
        gamma=config.gamma,
        death_penalty=config.death_penalty,
        starvation_penalty=config.death_penalty,
    )
    envs = VecSnakeEnv(num_envs=config.num_envs, reward_config=reward_cfg, seed=config.seed)

    model = SnakeActorCritic(
        in_channels=NUM_GRID_CHANNELS,
        scalar_dim=NUM_SCALAR_FEATURES,
        num_actions=NUM_ACTIONS,
        conv_channels=config.conv_channels,
        proj_channels=config.proj_channels,
        hidden_dim=config.hidden_dim,
    ).to(device)

    if config.resume_from is not None:
        ckpt = torch.load(config.resume_from, map_location=device)
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            model.load_state_dict(ckpt["state_dict"])
        else:
            model.load_state_dict(ckpt)
        print(f"Resumed weights from {config.resume_from}", flush=True)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.lr_start,
        eps=1e-5,
        weight_decay=config.weight_decay,
    )

    batch_size = config.num_envs * config.num_steps
    minibatch_size = batch_size // config.num_minibatches
    num_updates = max(1, config.total_timesteps // batch_size)

    # Preallocate rollout buffers
    obs_grids = torch.zeros(
        (config.num_steps, config.num_envs, NUM_GRID_CHANNELS, HEIGHT, WIDTH),
        dtype=torch.float32,
        device=device,
    )
    obs_scalars = torch.zeros(
        (config.num_steps, config.num_envs, NUM_SCALAR_FEATURES),
        dtype=torch.float32,
        device=device,
    )
    obs_gathers = torch.zeros(
        (config.num_steps, config.num_envs, NUM_GATHER_CELLS),
        dtype=torch.long,
        device=device,
    )
    obs_masks = torch.zeros(
        (config.num_steps, config.num_envs, NUM_ACTIONS),
        dtype=torch.bool,
        device=device,
    )
    actions = torch.zeros(
        (config.num_steps, config.num_envs),
        dtype=torch.long,
        device=device,
    )
    logprobs = torch.zeros(
        (config.num_steps, config.num_envs),
        dtype=torch.float32,
        device=device,
    )
    rewards = torch.zeros(
        (config.num_steps, config.num_envs),
        dtype=torch.float32,
        device=device,
    )
    dones = torch.zeros(
        (config.num_steps, config.num_envs),
        dtype=torch.float32,
        device=device,
    )
    values = torch.zeros(
        (config.num_steps, config.num_envs),
        dtype=torch.float32,
        device=device,
    )

    next_grid_np, next_scalars_np, next_gather_np, next_mask_np = envs.reset()
    next_grid = torch.from_numpy(next_grid_np).to(device)
    next_scalars = torch.from_numpy(next_scalars_np).to(device)
    next_gather = torch.from_numpy(next_gather_np).to(device)
    next_mask = torch.from_numpy(next_mask_np).to(device)
    next_done = torch.zeros(config.num_envs, dtype=torch.float32, device=device)

    recent_lengths: deque[int] = deque(maxlen=200)
    history: list[dict[str, float]] = []
    best_eval_mean = -1.0
    best_eval_metrics: dict[str, float] = {}
    global_step = 0
    start_time = time.perf_counter()

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"Starting Masked PPO training: {n_params:,} params | "
        f"{num_updates} updates x {batch_size:,} steps = {num_updates * batch_size:,} steps | "
        f"device={device}",
        flush=True,
    )

    for update in range(1, num_updates + 1):
        frac = (update - 1) / max(1, num_updates - 1)
        lr_now = config.lr_start + frac * (config.lr_end - config.lr_start)
        ent_coef = config.ent_coef_start + frac * (config.ent_coef_end - config.ent_coef_start)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr_now

        # Rollout collection
        model.eval()
        ep_finished_this_update = 0
        for step in range(config.num_steps):
            global_step += config.num_envs
            obs_grids[step] = next_grid
            obs_scalars[step] = next_scalars
            obs_gathers[step] = next_gather
            obs_masks[step] = next_mask
            dones[step] = next_done

            with torch.no_grad():
                action, logprob, _, value = model.get_action_and_value(
                    next_grid, next_scalars, next_gather, next_mask
                )
            values[step] = value
            actions[step] = action
            logprobs[step] = logprob

            g_np, s_np, ga_np, m_np, r_np, d_np, finished = envs.step(action.cpu().numpy())
            rewards[step] = torch.from_numpy(r_np).to(device)
            next_grid = torch.from_numpy(g_np).to(device)
            next_scalars = torch.from_numpy(s_np).to(device)
            next_gather = torch.from_numpy(ga_np).to(device)
            next_mask = torch.from_numpy(m_np).to(device)
            next_done = torch.from_numpy(d_np.astype(np.float32)).to(device)

            for info in finished:
                recent_lengths.append(int(info["length"]))
                ep_finished_this_update += 1

        # Compute GAE advantages & returns
        with torch.no_grad():
            next_value = model.get_value(next_grid, next_scalars, next_gather)
            advantages = torch.zeros_like(rewards)
            lastgaelam = torch.zeros(config.num_envs, dtype=torch.float32, device=device)
            for t in reversed(range(config.num_steps)):
                if t == config.num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - dones[t + 1]
                    nextvalues = values[t + 1]
                delta = rewards[t] + config.gamma * nextvalues * nextnonterminal - values[t]
                lastgaelam = delta + config.gamma * config.gae_lambda * nextnonterminal * lastgaelam
                advantages[t] = lastgaelam
            returns = advantages + values

        # Flatten batch
        b_grids = obs_grids.reshape(-1, NUM_GRID_CHANNELS, HEIGHT, WIDTH)
        b_scalars = obs_scalars.reshape(-1, NUM_SCALAR_FEATURES)
        b_gathers = obs_gathers.reshape(-1, NUM_GATHER_CELLS)
        b_masks = obs_masks.reshape(-1, NUM_ACTIONS)
        b_actions = actions.reshape(-1)
        b_logprobs = logprobs.reshape(-1)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values.reshape(-1)

        # PPO optimization epochs
        model.train()
        b_inds = np.arange(batch_size)
        clip_fracs: list[float] = []
        grad_norms: list[float] = []
        pg_losses: list[float] = []
        v_losses: list[float] = []
        ent_losses: list[float] = []
        approx_kl = 0.0

        for _ in range(config.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, batch_size, minibatch_size):
                end = start + minibatch_size
                mb_inds = b_inds[start:end]
                _, newlogprob, entropy, newvalue = model.get_action_and_value(
                    b_grids[mb_inds],
                    b_scalars[mb_inds],
                    b_gathers[mb_inds],
                    b_masks[mb_inds],
                    b_actions[mb_inds],
                )
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                with torch.no_grad():
                    approx_kl = float(((ratio - 1.0) - logratio).mean().item())
                    clip_fracs.append(
                        float(((ratio - 1.0).abs() > config.clip_coef).float().mean().item())
                    )

                mb_adv = b_advantages[mb_inds]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                pg_loss1 = -mb_adv * ratio
                clamped_ratio = torch.clamp(ratio, 1.0 - config.clip_coef, 1.0 + config.clip_coef)
                pg_loss2 = -mb_adv * clamped_ratio
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                v_loss_unclipped = F.smooth_l1_loss(
                    newvalue, b_returns[mb_inds], beta=2.0, reduction="none"
                )
                v_clipped = b_values[mb_inds] + torch.clamp(
                    newvalue - b_values[mb_inds],
                    -config.clip_coef,
                    config.clip_coef,
                )
                v_loss_clipped = F.smooth_l1_loss(
                    v_clipped, b_returns[mb_inds], beta=2.0, reduction="none"
                )
                v_loss = torch.max(v_loss_unclipped, v_loss_clipped).mean()

                entropy_loss = entropy.mean()
                loss = pg_loss - ent_coef * entropy_loss + config.vf_coef * v_loss

                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss detected at update {update}: {loss}")

                optimizer.zero_grad()
                loss.backward()
                grad_norm = float(
                    nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm).item()
                )
                if not np.isfinite(grad_norm):
                    raise RuntimeError(f"Non-finite grad_norm at update {update}: {grad_norm}")
                optimizer.step()

                grad_norms.append(grad_norm)
                pg_losses.append(float(pg_loss.item()))
                v_losses.append(float(v_loss.item()))
                ent_losses.append(float(entropy_loss.item()))

            if config.target_kl > 0 and approx_kl > config.target_kl:
                break

        w_stats = weight_stats(model)
        if w_stats["all_finite"] != 1.0:
            raise RuntimeError(f"Non-finite model weights detected at update {update}!")

        y_pred = b_values.cpu().numpy()
        y_true = b_returns.cpu().numpy()
        var_y = float(np.var(y_true))
        explained_var = 0.0 if var_y == 0.0 else float(1.0 - np.var(y_true - y_pred) / var_y)

        elapsed = time.perf_counter() - start_time
        train_mean = float(np.mean(recent_lengths)) if recent_lengths else 0.0
        train_max = float(np.max(recent_lengths)) if recent_lengths else 0.0

        record: dict[str, float] = {
            "update": float(update),
            "step": float(global_step),
            "elapsed_s": elapsed,
            "sps": global_step / max(elapsed, 1e-6),
            "lr": lr_now,
            "ent_coef": ent_coef,
            "train_mean_length": train_mean,
            "train_max_length": train_max,
            "episodes_in_update": float(ep_finished_this_update),
            "pg_loss": float(np.mean(pg_losses)),
            "v_loss": float(np.mean(v_losses)),
            "entropy": float(np.mean(ent_losses)),
            "approx_kl": approx_kl,
            "clip_frac": float(np.mean(clip_fracs)),
            "explained_var": explained_var,
            "grad_norm": float(np.mean(grad_norms)),
            "grad_norm_max": float(np.max(grad_norms)),
            "weight_l2_norm": w_stats["weight_l2_norm"],
            "weight_max_abs": w_stats["weight_max_abs"],
            "all_finite": w_stats["all_finite"],
        }

        do_eval = (update % config.eval_interval == 0) or (update == num_updates)
        if do_eval:
            eval_res = evaluate_policy(
                model,
                device=device,
                num_episodes=config.eval_episodes,
                max_steps=config.eval_max_steps,
                seed=10_000,
            )
            record["eval_mean_length"] = eval_res["mean_length"]
            record["eval_median_length"] = eval_res["median_length"]
            record["eval_std_length"] = eval_res["std_length"]
            record["eval_max_length"] = eval_res["max_length"]
            if eval_res["mean_length"] > best_eval_mean:
                best_eval_mean = eval_res["mean_length"]
                best_eval_metrics = eval_res
                save_checkpoint(config.checkpoint_path, model, eval_res, global_step)
            msg = (
                f"[Upd {update:4d}/{num_updates} | Step {global_step:8,d} | "
                f"{record['sps']:6.0f} sps] train={train_mean:5.2f} (max {train_max:3.0f}) | "
                f"EVAL={eval_res['mean_length']:5.2f} +/- {eval_res['std_length']:4.2f} "
                f"(med={eval_res['median_length']:4.1f}, max={eval_res['max_length']:3.0f}, "
                f"best={best_eval_mean:5.2f}) | w_l2={w_stats['weight_l2_norm']:5.2f} "
                f"w_max={w_stats['weight_max_abs']:.3f} g={record['grad_norm']:.3f} "
                f"kl={approx_kl:.4f} ev={explained_var:.2f}"
            )
            print(msg, flush=True)
        elif update % 5 == 0 or update == 1:
            msg = (
                f"[Upd {update:4d}/{num_updates} | Step {global_step:8,d} | "
                f"{record['sps']:6.0f} sps] train={train_mean:5.2f} (max {train_max:3.0f}) | "
                f"w_l2={w_stats['weight_l2_norm']:5.2f} w_max={w_stats['weight_max_abs']:.3f} "
                f"g={record['grad_norm']:.3f} kl={approx_kl:.4f} "
                f"ent={record['entropy']:.3f} ev={explained_var:.2f}"
            )
            print(msg, flush=True)

        history.append(record)

    summary = {
        "config": asdict(config),
        "best_eval_metrics": best_eval_metrics,
        "final_weight_stats": weight_stats(model),
        "history": history,
    }
    pathlib.Path(config.history_path).write_text(json.dumps(summary, indent=2))
    print(f"Saved training history to {config.history_path}", flush=True)
    print(
        f"Best checkpoint ({best_eval_mean:.2f} mean length) saved to {config.checkpoint_path}",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Masked PPO RL agent for LED-map Snake.")
    parser.add_argument("--total-timesteps", type=int, default=3_000_000)
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--num-steps", type=int, default=64)
    parser.add_argument("--num-minibatches", type=int, default=8)
    parser.add_argument("--update-epochs", type=int, default=3)
    parser.add_argument("--conv-channels", type=int, default=32)
    parser.add_argument("--proj-channels", type=int, default=8)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--gamma", type=float, default=0.992)
    parser.add_argument("--death-penalty", type=float, default=-2.0)
    parser.add_argument("--vf-coef", type=float, default=0.25)
    parser.add_argument("--lr-start", type=float, default=5e-4)
    parser.add_argument("--lr-end", type=float, default=3e-5)
    parser.add_argument("--ent-start", type=float, default=0.015)
    parser.add_argument("--ent-end", type=float, default=0.001)
    parser.add_argument("--eval-interval", type=int, default=25)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--num-threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-path", type=str, default=str(DEFAULT_CHECKPOINT_PATH))
    parser.add_argument("--history-path", type=str, default=str(DEFAULT_HISTORY_PATH))
    parser.add_argument("--resume-from", type=str, default=None)
    args = parser.parse_args()

    cfg = TrainConfig(
        total_timesteps=args.total_timesteps,
        num_envs=args.num_envs,
        num_steps=args.num_steps,
        num_minibatches=args.num_minibatches,
        update_epochs=args.update_epochs,
        conv_channels=args.conv_channels,
        proj_channels=args.proj_channels,
        hidden_dim=args.hidden_dim,
        gamma=args.gamma,
        death_penalty=args.death_penalty,
        vf_coef=args.vf_coef,
        lr_start=args.lr_start,
        lr_end=args.lr_end,
        ent_coef_start=args.ent_start,
        ent_coef_end=args.ent_end,
        eval_interval=args.eval_interval,
        eval_episodes=args.eval_episodes,
        num_threads=args.num_threads,
        seed=args.seed,
        checkpoint_path=args.checkpoint_path,
        history_path=args.history_path,
        resume_from=args.resume_from,
    )
    train_ppo(cfg)


if __name__ == "__main__":
    main()
