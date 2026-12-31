---
title: '6.6 Hands-On: Policy Gradient with Baseline'
---

# 6.6 Hands-on: Policy Gradient with a Value Baseline

> **Section goal**: Compare vanilla REINFORCE with REINFORCE plus a value baseline on `CartPole-v1`, and observe how $V(s)$ makes policy-gradient training faster and more stable.

> **Learning path**: [6.4 REINFORCE on CartPole](./cartpole) → [6.5 Value Baseline Experiment](./baseline-experiment) → **6.6 Policy Gradient with a Value Baseline**

> **Code and resources**: [reinforce_with_baseline.py](https://github.com/walkinglabs/hands-on-modern-rl/blob/main/code/chapter05_policy_gradient/reinforce_with_baseline.py) · [render_cartpole_baseline.py](https://github.com/walkinglabs/hands-on-modern-rl/blob/main/code/chapter05_policy_gradient/render_cartpole_baseline.py) · [reinforce_cartpole.py](https://github.com/walkinglabs/hands-on-modern-rl/blob/main/code/chapter05_policy_gradient/reinforce_cartpole.py) · [requirements.txt](https://github.com/walkinglabs/hands-on-modern-rl/blob/main/code/chapter05_policy_gradient/requirements.txt)

In the previous two sections, we (1) ran vanilla REINFORCE end-to-end, and (2) derived, mathematically, why introducing a baseline reduces variance. In this section, we put them side by side and look at the practical effect of replacing $G_t$ with $G_t - V(s_t)$.

## 6.6.1 Run The Comparison Experiment

```bash
pip install -r code/chapter05_policy_gradient/requirements.txt
```

```bash
python code/chapter05_policy_gradient/reinforce_with_baseline.py
```

This script trains two policies:

| Experiment                 | Update Signal  | Extra Network | Intuition                                                   |
| -------------------------- | -------------- | ------------- | ----------------------------------------------------------- |
| Vanilla REINFORCE          | $G_t$          | None          | Only cares about how many points this episode actually got  |
| REINFORCE + Value Baseline | $G_t - V(s_t)$ | Value Network | Cares about how much better than “expected from this state” |

Both runs start from seed 0 with the same initial policy. The vanilla update uses $G_t$. The baseline version saves the value predictions before fitting the critic on this episode and uses $G_t-V(s_t)$ for the policy update.

The script produces two plots and a table of measurements.

| Output File                                         | Description                                    |
| --------------------------------------------------- | ---------------------------------------------- |
| `output/reinforce_baseline_reward_comparison.png`   | Episode-reward curves for both methods         |
| `output/reinforce_baseline_variance_comparison.png` | Paired gradient variances at each fixed policy |
| `output/reinforce_gradient_variance.csv`            | Both measurements at every checkpoint          |

If you also want to export replay GIFs:

```bash
python code/chapter05_policy_gradient/render_cartpole_baseline.py \
  --episodes 500 \
  --seed 0
```

## 6.6.2 Read The Reward Curve

![Reward-curve comparison on CartPole between vanilla REINFORCE and REINFORCE + Value Baseline. With the value baseline, the agent approaches the 500-step cap earlier; vanilla REINFORCE learns more slowly and fluctuates more.](../../chapter08_policy_gradient/images/reinforce-baseline-cartpole-reward.png)

In the plot, the light line is the raw return of each episode, and the dark line is a moving average.

In this run, vanilla REINFORCE achieved an average return of about `95.1` over the last 50 episodes. It is learning, but it learns slowly, and there is a clear drop midway through training. After adding the value baseline, the average return over the last 50 episodes is about `482.1`, already very close to CartPole’s `500`-step cap.

The baseline run approached the return limit earlier in this example. Repeating the experiment across several seeds would show how consistent the difference is.

## 6.6.3 Watch The Replays

The reward curve tells you the average trend; replays tell you what the policy is actually doing.

**Vanilla REINFORCE: it can hold for a while, but it still drifts off and over-corrects easily.**
In this rendering, the return is `166`. The policy is no longer random, but once the pole deviates, the corrections are not stable enough.

![CartPole replay after training with vanilla REINFORCE: the policy has learned part of the balancing behavior, but it still gradually becomes unstable.](../../chapter08_policy_gradient/images/cartpole-vanilla-reinforce.gif)

**REINFORCE + Value Baseline: it pulls the pole back toward the center more consistently.**
The deterministic replay reached the `500`-step time limit. It illustrates performance from one initial state.

![CartPole replay after training with REINFORCE + Value Baseline: the policy corrects the pole angle more stably.](../../chapter08_policy_gradient/images/cartpole-reinforce-baseline.gif)

## 6.6.4 Measuring Gradient Variance at a Fixed Policy

As training progresses, the policy itself changes. To isolate sampling noise, pause the baseline run every 100 episodes, freeze both networks, and draw 128 fresh episodes. Compute two gradients from each episode, one with $G_t$ and one with $G_t-V(s_t)$. This measurement uses a separate random stream and makes no parameter updates.

![Paired gradient variances with raw returns and with a value baseline at six policy checkpoints.](../../chapter08_policy_gradient/images/reinforce-baseline-cartpole-variance.png)

Each bar sums the sample variances of the actor gradient coordinates. The [previous section](./baseline-experiment) explains the calculation.

At initialization, the sums were `9.85` and `9.87`, so the baseline did not help yet. At episode 500 the same frozen policy gave `135.27` with raw returns and `10.64` with the baseline, about `7.9%` of the former. Compare the two bars within a checkpoint. Each checkpoint represents a different policy.

## 6.6.5 What Exactly Changed In The Code

The core update in vanilla REINFORCE is:

```python
returns_t = torch.FloatTensor(returns)
log_probs = torch.log(action_probs + 1e-8)
loss = -(log_probs * returns_t).mean()
```

Here `returns_t` is $G_t$. If an episode happens to last a long time, then every action on that trajectory is reinforced with a large weight, including many actions that merely “didn’t cause trouble by chance”.

After adding a value baseline, the script introduces an additional value network:

```python
values = value_net(states_t)
value_loss = nn.MSELoss()(values, returns_t)
```

The value network learns: starting from state $s_t$, how many points do we typically get? Then the policy network no longer uses $G_t$ directly; it uses the advantage instead:

```python
advantages = returns_t - values.detach()
policy_loss = -(log_probs * advantages).mean()
```

If `advantages` is positive, the outcome following this step is better than expected, so the corresponding action should become more frequent. If it is negative, the outcome is worse than expected, so the action should become less frequent.

Here `values` comes from the forward pass before this episode's critic update. `detach()` keeps the policy loss from updating the critic. Fitting the critic first and then recomputing the predictions could make the baseline depend on the sampled action through the return. The expectation argument in Section 6.2 applies to episode sums. This experiment averages over steps, and episode length depends on the actions, so we measure the variance of this update separately.

## 6.6.6 Re-Interpret It Back In The Scene

Suppose the cart has already brought the pole close to vertical. If, from that state, the agent can typically last for a long time, then lasting a few more steps does not mean the last action was magically correct. It is simply the natural result of being in a good state. In such a situation, $V(s_t)$ is large, and subtracting it prevents the advantage from being exaggerated.

Conversely, if the pole is already leaning substantially, but the cart executes a correct action and “saves the situation”, then the realized return may be clearly above the value network’s expectation. Now $G_t - V(s_t)$ is positive, and the policy receives a sharper, more decisive reinforcement signal for that corrective action.

The baseline makes learning “finer-grained” than looking only at the total score. Getting 100 points in a dangerous state and getting 100 points in an easy state do not mean the same thing.

## 6.6.7 Common Misreadings

**Misreading 1: A value baseline makes the reward larger.**
The value baseline does not alter environment rewards. In CartPole, each step still gives `+1`. What changes is how training interprets and uses these rewards.

**Misreading 2: The larger the baseline, the better.**
If the baseline estimate is poor, the advantage will also be noisy. We use a value network to learn $V(s)$ precisely because different states have different reasonable average returns. A fixed constant baseline can only handle very simple, stateless problems.

**Misreading 3: With a value baseline, it is already Actor-Critic.**
This section is still REINFORCE with a Value Baseline. It waits until an entire episode ends, then uses the Monte Carlo return $G_t$ for updates. In the next chapter, Actor-Critic will go further by replacing the full return with a TD target, enabling updates at every step.

## Exercises

1. Change `num_episodes` to `200`, and see which method learns a usable policy earlier.
2. Change the learning rate from `1e-3` to `5e-4` or `2e-3`, and compare whether the value baseline is still more stable.
3. Print `advantages.mean()` and `advantages.std()` in the script, and observe whether the advantage signal fluctuates around 0.
4. Change the hidden size of the Value Network from `128` to `32`, and see whether weakening the baseline estimate makes the training curve noisier.

## Section Summary

This lab connects the runnable experiment to the main idea of the section. Use the reported metrics together with replay or task-level evaluation, and keep conclusions within the conditions that were actually tested.
