# 6.6 动手：带价值基线的策略梯度

> **本节目标**：在 `CartPole-v1` 上对比原始 REINFORCE 和 REINFORCE + Value Baseline，观察 $V(s)$ 如何让策略梯度训练更快、更稳。

> **学习路径**：[6.4 REINFORCE 控制 CartPole](./cartpole) → [6.5 价值基线实验](./baseline-experiment) → **6.6 带价值基线的策略梯度**

> **本节代码与资源**：[reinforce_with_baseline.py](https://github.com/walkinglabs/hands-on-modern-rl/blob/main/code/chapter05_policy_gradient/reinforce_with_baseline.py) · [render_cartpole_baseline.py](https://github.com/walkinglabs/hands-on-modern-rl/blob/main/code/chapter05_policy_gradient/render_cartpole_baseline.py) · [reinforce_cartpole.py](https://github.com/walkinglabs/hands-on-modern-rl/blob/main/code/chapter05_policy_gradient/reinforce_cartpole.py) · [requirements.txt](https://github.com/walkinglabs/hands-on-modern-rl/blob/main/code/chapter05_policy_gradient/requirements.txt)

前两节分别跑了 vanilla REINFORCE 和推导了基线降方差的数学原理。本节把两者放在一起对比，看看 $G_t - V(s_t)$ 相比 $G_t$ 的实际效果。

## 6.6.1 运行对比实验

```bash
pip install -r code/chapter05_policy_gradient/requirements.txt
```

```bash
python code/chapter05_policy_gradient/reinforce_with_baseline.py
```

这个脚本会训练两个策略：

| 实验                       | 更新信号       | 额外网络      | 直观含义                             |
| -------------------------- | -------------- | ------------- | ------------------------------------ |
| Vanilla REINFORCE          | $G_t$          | 无            | 只看这一回合之后实际拿了多少分       |
| REINFORCE + Value Baseline | $G_t - V(s_t)$ | Value Network | 看实际结果比当前状态的平均预期好多少 |

两次训练都从随机种子 0 开始，使用相同的初始策略。原始版本用 $G_t$ 更新。带基线的版本在学习本回合数据之前，先记下价值网络的预测，再用 $G_t-V(s_t)$ 更新策略。

脚本会生成两张图和一份数据表。

| 输出文件                                            | 说明                         |
| --------------------------------------------------- | ---------------------------- |
| `output/reinforce_baseline_reward_comparison.png`   | 两种方法的回合奖励曲线       |
| `output/reinforce_baseline_variance_comparison.png` | 固定策略下配对测得的梯度方差 |
| `output/reinforce_gradient_variance.csv`            | 各检查点的两组测量值         |

如果希望同时导出回放 GIF：

```bash
python code/chapter05_policy_gradient/render_cartpole_baseline.py \
  --episodes 500 \
  --seed 0
```

## 6.6.2 看奖励曲线

![CartPole 上原始 REINFORCE 与 REINFORCE + Value Baseline 的奖励曲线对比。Value Baseline 版本更早接近 500 步上限，原始版本学习更慢且波动更明显。](./images/reinforce-baseline-cartpole-reward.png)

图中浅色线是单个 episode 的原始回报，深色线是滑动平均。

这次运行中，原始 REINFORCE 的最后 50 回合平均回报约为 `95.1`——它确实在学习，但过程比较慢，中途还有明显回落。加入价值基线后，最后 50 回合平均回报约为 `482.1`，已经非常接近 CartPole 的 `500` 步上限。

在这次训练中，带基线的策略更早接近回报上限。要判断这种差异在多大程度上可以复现，还需要用多个随机种子重复实验。

## 6.6.3 看回放

曲线说明平均趋势，回放则说明策略到底在做什么。

**Vanilla REINFORCE：能坚持一段时间，但仍然容易越调越偏。**
这次渲染回报为 `166`。它已经不再是随机策略，但杆子偏离后修正不够稳定。

![Vanilla REINFORCE 训练后的 CartPole 回放：策略已经学到一部分平衡动作，但仍会逐渐失稳。](./images/cartpole-vanilla-reinforce.gif)

**REINFORCE + Value Baseline：更稳定地把杆子拉回中心附近。**
这次确定性回放坚持了 `500` 步，达到环境的时间上限。回放只展示一次起始状态下的表现。

![REINFORCE + Value Baseline 训练后的 CartPole 回放：策略能更稳定地修正杆子角度。](./images/cartpole-reinforce-baseline.gif)

## 6.6.4 在固定策略下测量梯度方差

如果策略一直在变，相邻回合的差异可能来自策略本身。我们在带基线的训练中每隔 100 回合暂停一次，固定策略和价值网络，另外采样 128 条轨迹。每条轨迹都算两次梯度，一次用 $G_t$，另一次用 $G_t-V(s_t)$。测量使用独立的随机数序列，期间两张网络都不更新。

![固定六个训练阶段的策略，分别比较使用回报和减去价值基线后的梯度方差。](./images/reinforce-baseline-cartpole-variance.png)

图中每根柱子是所有策略参数的梯度样本方差之和。[上一节](./baseline-experiment)给出了计算过程。

刚初始化时，两种权重得到的方差之和分别为 `9.85` 和 `9.87`，基线还没有带来改善。第 500 回合固定同一策略后，直接用回报得到 `135.27`，减去价值基线后为 `10.64`，约为前者的 `7.9%`。比较时要看同一检查点的两根柱子，各检查点的策略已经不同。

## 6.6.5 代码里到底改了什么

原始 REINFORCE 的核心更新：

```python
returns_t = torch.FloatTensor(returns)
log_probs = torch.log(action_probs + 1e-8)
loss = -(log_probs * returns_t).mean()
```

这里的 `returns_t` 就是 $G_t$。如果某一回合刚好撑了很久，这段轨迹里的所有动作都会被较大权重强化——包括很多"碰巧没有出事"的动作。

加入价值基线后，脚本多了一个价值网络：

```python
values = value_net(states_t)
value_loss = nn.MSELoss()(values, returns_t)
```

价值网络学习的是：从状态 $s_t$ 出发，通常能拿多少分。然后策略网络不再直接使用 $G_t$，而是使用优势：

```python
advantages = returns_t - values.detach()
policy_loss = -(log_probs * advantages).mean()
```

如果 `advantages` 为正，说明这一步之后比预期更好，对应动作应该更常出现；如果为负，说明这一步之后比预期更差，对应动作应该减少。

这里的 `values` 来自本次价值网络更新前的前向计算。`detach()` 切断策略损失到价值网络的梯度。若先拟合本回合再重新预测，基线就可能通过本次回报依赖当前动作。第 6.2 节的期望不变结论适用于按回合求和的估计量。这里按步取平均，回合长度也受动作影响，因此我们单独测量实际更新的方差。

## 6.6.6 回到画面中理解

小车已经把杆子扶到接近竖直的位置。如果它本来就能从这个状态继续坚持很久，那么多坚持几步并不说明刚才那个动作特别神奇——这只是一个好状态本来就应该有的结果。此时 $V(s_t)$ 会比较高，减掉它以后，优势不会被夸大。

反过来，如果杆子已经明显倾斜，小车却通过一个正确动作把局面救回来，实际回报可能明显超过价值网络的预期。这时 $G_t - V(s_t)$ 为正，策略会更明确地强化这个补救动作。

价值基线比"只看总分"更细的地方在于：同样是拿到 100 分，在危险状态下拿到 100 分，和在容易状态下拿到 100 分，含义并不一样。

## 6.6.7 常见误读

**误读一：价值基线会让奖励变大。**
价值基线不改环境奖励。CartPole 每一步仍然只给 `+1`。它改变的是训练时如何解释这些奖励。

**误读二：基线越大越好。**
如果基线估计很差，优势也会很吵。这里使用价值网络学习 $V(s)$，是因为状态不同，合理的平均回报也不同。一个固定常数基线只能处理很简单的无状态问题。

**误读三：有价值基线就是 Actor-Critic。**
本节仍然是 REINFORCE with Value Baseline。它要等一个完整 episode 结束，用 Monte Carlo 回报 $G_t$ 更新。下一章的 Actor-Critic 会进一步用 TD 目标替代完整回报，做到每一步都可以更新。

## 本节小结

- 原始 REINFORCE 直接使用 $G_t$ 更新策略，单条轨迹的偶然性会带来较大方差。
- 价值网络估计 $V(s_t)$，优势 $G_t-V(s_t)$ 衡量实际结果相对当前状态预期的好坏。
- 判断基线是否有效，要同时比较奖励曲线、梯度方差和策略回放。

## 练习

1. 把 `num_episodes` 改成 `200`，观察两种方法谁更早学到可用策略。
2. 把学习率从 `1e-3` 改成 `5e-4` 或 `2e-3`，比较价值基线是否仍然更稳。
3. 在脚本中打印 `advantages.mean()` 和 `advantages.std()`，观察优势信号是否围绕 0 波动。
4. 把 Value Network 的隐藏层从 `128` 改成 `32`，观察基线估计变弱后训练曲线是否更抖。
