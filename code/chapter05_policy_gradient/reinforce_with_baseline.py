"""
Chapter 5: REINFORCE with Baseline -- variance reduction comparison experiment
Compares vanilla REINFORCE against a version with a baseline (Value Network) added

Core problem: vanilla REINFORCE has high gradient variance, making training unstable
Solution: replace the raw return with an advantage function
    advantage = G_t - V(s_t)
    where V(s_t) is a value network's estimate of the state

Why can a baseline reduce variance?
    - A good estimate of V(s_t) removes predictable variation in returns.
    - For a fixed, action-independent baseline b, the conditional mean of
      grad log pi(a_t|s_t) * b(s_t) is zero. This preserves the expected
      score-weighted update even though subtracting b changes the return.
    - Both experiments average steps uniformly. The discounted episode
      gradient also weights each step by gamma**t before summing.

How to run:
    python reinforce_with_baseline.py
"""

import csv
import os
import random
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import gymnasium as gym
import matplotlib.pyplot as plt

SEED = 0
PROBE_EPISODES = 128

# ==========================================
# Part 1: Network architecture definitions
# ==========================================
class PolicyNetwork(nn.Module):
    """
    Policy network (Actor): state -> action probabilities

    Architecture: 4 -> 128 -> 128 -> 2 (Softmax output)
    """

    def __init__(self, state_dim=4, action_dim=2, hidden_dim=128):
        super(PolicyNetwork, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x):
        logits = self.network(x)
        probs = torch.softmax(logits, dim=-1)
        return probs


class ValueNetwork(nn.Module):
    """
    Value network (Baseline/Critic): state -> value estimate

    Architecture: 4 -> 128 -> 128 -> 1 (scalar output)
    Used to estimate V(s), the expected cumulative return starting from state s

    This network is the "baseline": by subtracting V(s), we get the advantage function A(s)
    """

    def __init__(self, state_dim=4, hidden_dim=128):
        super(ValueNetwork, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),  # Output a single scalar value
        )

    def forward(self, x):
        return self.network(x).squeeze(-1)  # Drop the last dimension, yielding [batch_size]


# ==========================================
# Part 2: Compute discounted cumulative returns
# ==========================================
def compute_returns(rewards, gamma=0.99):
    """
    Compute the discounted cumulative return G_t = r_t + gamma * r_{t+1} + gamma^2 * r_{t+2} + ...

    Args:
        rewards: list of immediate rewards
        gamma: discount factor
    Returns:
        returns: list of discounted cumulative returns
    """
    returns = [0.0] * len(rewards)
    G = 0.0
    for t in reversed(range(len(rewards))):
        G = rewards[t] + gamma * G
        returns[t] = G
    return returns


# ==========================================
# Part 3: Collect an episode trajectory
# ==========================================
def collect_episode(policy, env):
    """
    Use the current policy to collect data for one full episode

    Args:
        policy: policy network
        env: environment
    Returns:
        states, actions, rewards, episode_reward
    """
    state, _ = env.reset()
    states, actions, rewards = [], [], []
    done, truncated = False, False

    while not (done or truncated):
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            probs = policy(state_tensor)
        dist = torch.distributions.Categorical(probs)
        action = dist.sample().item()

        next_state, reward, done, truncated, _ = env.step(action)

        states.append(state)
        actions.append(action)
        rewards.append(reward)
        state = next_state

    episode_reward = sum(rewards)
    return states, actions, rewards, episode_reward


def policy_loss(policy, states, actions, weights):
    """The same per-episode mean loss is used for training and measurement."""
    probs = policy(states)
    action_probs = probs.gather(1, actions.unsqueeze(1)).squeeze(1)
    log_probs = torch.log(action_probs + 1e-8)
    return -(log_probs * weights.detach()).mean()


# ==========================================
# Part 4: Vanilla REINFORCE training
# ==========================================
def train_vanilla_reinforce(num_episodes=500, gamma=0.99, lr=1e-3, seed=SEED):
    """
    Vanilla REINFORCE (no baseline). Return episode rewards and the trained policy.

    Loss = -mean_t [log pi(a_t|s_t) * G_t]
    Uses the discounted cumulative return G_t directly as the weight
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = gym.make("CartPole-v1")
    env.reset(seed=seed)
    policy = PolicyNetwork(
        state_dim=env.observation_space.shape[0],
        action_dim=env.action_space.n,
    )
    optimizer = optim.Adam(policy.parameters(), lr=lr)

    episode_rewards = []

    for episode in range(num_episodes):
        # Collect a trajectory
        states, actions, rewards, episode_reward = collect_episode(policy, env)

        # Compute returns
        returns = compute_returns(rewards, gamma)

        # Convert to tensors
        states_t = torch.FloatTensor(np.array(states))
        actions_t = torch.LongTensor(actions)
        returns_t = torch.FloatTensor(returns)

        loss = policy_loss(policy, states_t, actions_t, returns_t)

        # Update
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        episode_rewards.append(episode_reward)

        if (episode + 1) % 100 == 0:
            avg = np.mean(episode_rewards[-50:])
            print(f"  [Vanilla] Episode {episode+1:4d} | Last-50 avg: {avg:6.1f}")

    env.close()
    return episode_rewards, policy


# ==========================================
# Part 5: REINFORCE with Baseline training
# ==========================================
def train_reinforce_with_baseline(
    num_episodes=500, gamma=0.99, lr=1e-3, seed=SEED, on_checkpoint=None
):
    """
    REINFORCE + value baseline. Return episode rewards and the trained policy.

    Sample advantage: A_hat_t = G_t - V(s_t)
    Policy loss: -mean_t [log pi(a_t|s_t) * A_hat_t]
    Value loss: MSE(V(s_t), G_t)

    Two networks are trained simultaneously:
        - The policy network learns "which actions are better" (relative to the baseline)
        - The value network learns "how many points this state is worth on average" (the baseline)
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = gym.make("CartPole-v1")
    env.reset(seed=seed)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    # Initialize the policy network and value network
    policy = PolicyNetwork(state_dim=state_dim, action_dim=action_dim)
    # Keep the actor's initial weights and action RNG aligned with the vanilla run.
    with torch.random.fork_rng(devices=[]):
        value_net = ValueNetwork(state_dim=state_dim)

    # Each network gets its own optimizer
    policy_optimizer = optim.Adam(policy.parameters(), lr=lr)
    value_optimizer = optim.Adam(value_net.parameters(), lr=lr)

    episode_rewards = []
    if on_checkpoint is not None:
        on_checkpoint(0, policy, value_net)

    for episode in range(num_episodes):
        # Collect a trajectory
        states, actions, rewards, episode_reward = collect_episode(policy, env)

        # Compute returns
        returns = compute_returns(rewards, gamma)

        # Convert to tensors
        states_t = torch.FloatTensor(np.array(states))
        actions_t = torch.LongTensor(actions)
        returns_t = torch.FloatTensor(returns)

        # Use the critic's prediction from BEFORE fitting this trajectory.
        values = value_net(states_t)
        advantages = returns_t - values.detach()
        value_loss = nn.MSELoss()(values, returns_t)

        value_optimizer.zero_grad()
        value_loss.backward()
        value_optimizer.step()

        loss = policy_loss(policy, states_t, actions_t, advantages)
        policy_optimizer.zero_grad()
        loss.backward()
        policy_optimizer.step()

        if on_checkpoint is not None and (episode + 1) % 100 == 0:
            on_checkpoint(episode + 1, policy, value_net)

        episode_rewards.append(episode_reward)

        if (episode + 1) % 100 == 0:
            avg = np.mean(episode_rewards[-50:])
            print(f"  [Value Baseline] Episode {episode+1:4d} | Last-50 avg: {avg:6.1f}")

    env.close()
    return episode_rewards, policy


# ==========================================
# Part 6: Paired gradient estimates at a fixed policy
# ==========================================
def episode_gradient(policy, states, actions, weights):
    """One ascent direction, flattened across all actor parameters."""
    objective = -policy_loss(policy, states, actions, weights)
    grads = torch.autograd.grad(objective, tuple(policy.parameters()))
    return torch.cat([g.flatten() for g in grads])


def variance_trace(gradients):
    """Sum the sample variances of the coordinates of [episodes, parameters]."""
    if len(gradients) < 2:
        raise ValueError("Gradient variance needs at least two episodes")
    return torch.stack(gradients).double().var(dim=0, unbiased=True).sum().item()


def measure_gradient_variance(policy, value_net, gamma, seed, episodes=PROBE_EPISODES):
    """Evaluate both estimators on each fresh trajectory without updating either net."""
    with torch.random.fork_rng(devices=[]), gym.make("CartPole-v1") as env:
        # This CPU-only probe must not advance training's sampling stream.
        torch.random.default_generator.manual_seed(seed)
        env.reset(seed=seed)
        raw_grads, centered_grads = [], []
        for _ in range(episodes):
            states, actions, rewards, _ = collect_episode(policy, env)
            states = torch.as_tensor(np.array(states), dtype=torch.float32)
            actions = torch.as_tensor(actions, dtype=torch.long)
            returns = torch.tensor(compute_returns(rewards, gamma), dtype=torch.float32)
            with torch.no_grad():
                advantages = returns - value_net(states)
            raw_grads.append(episode_gradient(policy, states, actions, returns))
            centered_grads.append(episode_gradient(policy, states, actions, advantages))

    return variance_trace(raw_grads), variance_trace(centered_grads)


def run_comparison():
    num_episodes = 500
    gamma = 0.99
    lr = 1e-3
    measurements = []

    def probe(episode, policy, value_net):
        raw, centered = measure_gradient_variance(policy, value_net, gamma, 10000 + episode)
        measurements.append((episode, raw, centered))
        print(f"Episode {episode:3d} | gradient variance trace, raw {raw:.6f}, centered {centered:.6f}")

    vanilla_rewards, _ = train_vanilla_reinforce(num_episodes, gamma, lr)
    baseline_rewards, _ = train_reinforce_with_baseline(
        num_episodes, gamma, lr, on_checkpoint=probe
    )
    print(f"Vanilla last-50 mean reward: {np.mean(vanilla_rewards[-50:]):.2f}")
    print(f"Value baseline last-50 mean reward: {np.mean(baseline_rewards[-50:]):.2f}")

    os.makedirs("output", exist_ok=True)
    with open("output/reinforce_gradient_variance.csv", "w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["training_episode", "raw_trace", "baseline_trace"])
        writer.writerows(measurements)
    plot_reward_comparison(vanilla_rewards, baseline_rewards)
    plot_variance_comparison(measurements)
    if plt.get_backend().lower() != "agg":
        plt.show()


# ==========================================
# Part 7: Reward curves and paired measurements
# ==========================================
COLORS = ("#2C61A4", "#B54818")


def plot_reward_comparison(vanilla_rewards, baseline_rewards, window=50):
    fig, ax = plt.subplots(figsize=(9, 4.6), layout="constrained")
    for rewards, color, label in zip(
        [vanilla_rewards, baseline_rewards], COLORS, ["Vanilla REINFORCE", "Value baseline"]
    ):
        x = np.arange(1, len(rewards) + 1)
        ax.plot(x, rewards, color=color, alpha=0.18, linewidth=0.9)
        smooth = np.convolve(rewards, np.ones(window) / window, mode="valid")
        ax.plot(x[window - 1:], smooth, color=color, label=label, linewidth=2.3)
    ax.set(title=f"CartPole training returns  ·  {window}-episode moving average",
           xlabel="Training episode", ylabel="Episode return", ylim=(0, 525))
    ax.legend(loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    fig.savefig("output/reinforce_baseline_reward_comparison.png", dpi=170)


def plot_variance_comparison(measurements):
    checkpoints, raw, centered = np.asarray(measurements).T
    fig, ax = plt.subplots(figsize=(9, 4.6), layout="constrained")
    x = np.arange(len(checkpoints))
    for values, offset, color, label in [
        (raw, -0.19, COLORS[0], "Return"),
        (centered, 0.19, COLORS[1], "Return minus value"),
    ]:
        bars = ax.bar(x + offset, values, width=0.36, color=color, label=label)
        ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=9)
    ax.set_xticks(x, checkpoints.astype(int))
    ax.set(title=f"Gradient variance at a fixed policy  ·  {PROBE_EPISODES} paired episodes per checkpoint",
           xlabel="Training episode of the frozen policy", ylabel="Sum of coordinate variances")
    ax.set_axisbelow(True)
    ax.margins(y=0.24)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncols=2, loc="upper center")
    fig.savefig("output/reinforce_baseline_variance_comparison.png", dpi=170)


if __name__ == "__main__":
    run_comparison()
