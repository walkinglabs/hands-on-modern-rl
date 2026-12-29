"""
Render CartPole rollouts for the value baseline experiment.

This script trains two policies on CartPole-v1:
1. Vanilla REINFORCE
2. REINFORCE with a value baseline

It then renders deterministic rollouts as GIFs for the course notes.
"""

import argparse
from pathlib import Path

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
import torch
if __package__:
    from .reinforce_with_baseline import train_reinforce_with_baseline, train_vanilla_reinforce
else:
    from reinforce_with_baseline import train_reinforce_with_baseline, train_vanilla_reinforce


def render_policy(policy, output, seed=0, max_steps=500, fps=30):
    env = gym.make("CartPole-v1", render_mode="rgb_array")
    state, _ = env.reset(seed=seed)
    frames = []
    total_reward = 0.0

    for _ in range(max_steps):
        frames.append(env.render())
        state_t = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            action = int(torch.argmax(policy(state_t), dim=-1).item())
        state, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
        if terminated or truncated:
            frames.append(env.render())
            break

    env.close()
    imageio.mimsave(output, frames, fps=fps)
    return total_reward, len(frames)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("docs/chapter08_policy_gradient/images"),
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    vanilla_rewards, vanilla_policy = train_vanilla_reinforce(args.episodes, seed=args.seed)
    baseline_rewards, baseline_policy = train_reinforce_with_baseline(args.episodes, seed=args.seed)

    vanilla_return, vanilla_frames = render_policy(
        vanilla_policy,
        args.output_dir / "cartpole-vanilla-reinforce.gif",
        seed=args.seed,
    )
    baseline_return, baseline_frames = render_policy(
        baseline_policy,
        args.output_dir / "cartpole-reinforce-baseline.gif",
        seed=args.seed,
    )

    print("Vanilla final 50 mean:", float(np.mean(vanilla_rewards[-50:])))
    print("Baseline final 50 mean:", float(np.mean(baseline_rewards[-50:])))
    print("Vanilla GIF return:", vanilla_return, "frames:", vanilla_frames)
    print("Baseline GIF return:", baseline_return, "frames:", baseline_frames)


if __name__ == "__main__":
    main()
