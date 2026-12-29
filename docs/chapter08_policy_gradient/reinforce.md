# 6.1 策略梯度与 REINFORCE

第 3 章走了路线一——先学 $Q(s,a)$ 给每个动作打分，再选分数最高的（回顾：[Q(s,a) 与贪心策略](../chapter03_mdp/value-q)）。经典 DQN 在 CartPole 和 Atari 上效果很好，但它需要枚举网络输出的所有动作再取最大值，因此直接适用于有限离散动作空间。

CartPole 只有"左推"和"右推"两个选项，枚举很直接。但如果要控制一个机械臂——肩关节、肘关节、腕关节各有多个自由度，每个自由度都能施加连续力矩——就无法为无限多个动作逐一输出 $Q$ 值。大模型的词表虽然有限，但生成需要在庞大的序列状态空间中逐步决策，还要保留随机采样能力，因此也更适合直接参数化策略分布。

那就换一条路：**跳过 $Q$ 值，直接学策略 $\pi_\theta(a|s)$**。这正是第 2 章[策略目标 $J(\theta)$](../chapter03_mdp/policy-value)的核心思路——定义一个策略目标函数 $J(\theta)$，然后直接优化参数 $\theta$ 使 $J(\theta)$ 最大。两条路线的差异可以概括为：

|            | Value-Based（DQN）                                                                  | Policy-Based（策略梯度）                 |
| ---------- | ----------------------------------------------------------------------------------- | ---------------------------------------- |
| 学什么     | $Q(s,a)$：每个动作值多少分                                                          | $\pi_\theta(a\|s)$：每个动作该做多大概率 |
| 怎么选动作 | $\arg\max_a Q(s,a)$（取最高分）                                                     | 从 $\pi_\theta(\cdot\|s)$ 中采样         |
| 策略形式   | 确定性（永远选最高分）                                                              | 随机性（天然探索）                       |
| 动作空间   | 仅离散                                                                              | 离散 + 连续                              |
| 数据利用   | Off-policy（可复用旧数据）                                                          | On-policy（必须用新数据）                |

两条路线各有优劣，并非水火不容——第 7 章的 Actor-Critic 会把它们合并：用策略网络做决策，用价值网络降低方差。在那之前，先把 Policy-Based 这条路的数学基础打扎实。两条路线的逐步对比见补充阅读：[为什么需要策略梯度](./pg-necessity)。

::: tip 前置知识回顾
本章会频繁用到以下概念，如果记不清了，点进去复习一下再继续：

- [策略 $\pi_\theta$ 与目标函数 $J(\theta)$](../chapter03_mdp/policy-value)——参数化策略怎么表示？怎么定义"策略有多好"？
- [MC 方法](../chapter03_mdp/dp-mc-td)——"跑完一整趟再回头看"，REINFORCE 的采样基础
- [状态价值 $V(s)$](../chapter03_mdp/value-bellman)——"平均能拿多少分"，基线的来源
:::

本节回答两个问题：用什么指标衡量"策略有多好"？怎么优化这个指标？

## 策略目标函数

第 2 章引入过[策略目标函数](../chapter03_mdp/policy-value) $J(\theta)$——衡量"这个策略整体上有多好"。答案很自然：在所有可能的起点上，策略 $\pi_\theta$ 期望能累积的[折扣总奖励](../chapter03_mdp/mdp)。

$$J(\theta) = \mathbb{E}_{\pi_\theta} \left[ \sum_{t=0}^{\infty} \gamma^t r_t \right]$$

| 符号                      | 角色     | 含义                                                 |
| ------------------------- | -------- | ---------------------------------------------------- |
| $\theta$                  | 策略参数 | 神经网络的权重——调它们就改变策略的行为               |
| $\pi_\theta$              | 策略函数 | 给定状态，输出每个动作的概率分布                     |
| $J(\theta)$               | 目标函数 | 策略的"成绩单"——参数为 $\theta$ 的策略平均能拿多少分 |
| $\mathbb{E}_{\pi_\theta}$ | 期望     | 按策略 $\pi_\theta$ 行动很多很多次，取平均           |
| $\gamma^t r_t$            | 折扣奖励 | 第 $t$ 步的奖励，越远未来的奖励越"不值钱"            |

$J(\theta)$ 就是北极星——目标很简单：找到让 $J(\theta)$ 最大的参数 $\theta$。

### 一个 3 步 episode 的 $J(\theta)$

假设一个 episode 只有 3 步，每步拿到奖励 $r_0=1$，$r_1=2$，$r_2=3$，折扣因子 $\gamma=0.9$。这条轨迹的折扣总回报为

$$
\begin{aligned}
\sum_{t=0}^{2} \gamma^t r_t &= \gamma^0 r_0 + \gamma^1 r_1 + \gamma^2 r_2 \\
&= 0.9^0 \times 1 + 0.9^1 \times 2 + 0.9^2 \times 3 \\
&= 1 \times 1 + 0.9 \times 2 + 0.81 \times 3 \\
&= 1 + 1.8 + 2.43 \\
&= 5.23.
\end{aligned}
$$

这是**一条**轨迹的回报。$J(\theta)$ 是所有可能轨迹回报的期望——按策略 $\pi_\theta$ 跑无数次，取平均。不同的策略 $\pi_\theta$ 产生不同的轨迹分布，因此 $J(\theta)$ 不同。假设策略甲倾向于选择高奖励路径，策略乙倾向于选择低奖励路径：

| 策略 | 可能轨迹的平均回报 | $J(\theta)$ |
| ---- | ------------------ | ----------- |
| 甲   | 平均拿 $5.23$ 左右 | 较大        |
| 乙   | 平均拿 $2.10$ 左右 | 较小        |

优化目标就是找到让 $J(\theta)$ 最大（即平均回报最高）的参数 $\theta$。

## 梯度上升

怎么让 $J(\theta)$ 变大？深度学习里最经典的招数：沿着梯度方向走。

$$\theta \leftarrow \theta + \alpha \, \nabla_\theta J(\theta)$$

| 符号                      | 角色     | 含义                                       |
| ------------------------- | -------- | ------------------------------------------ |
| $\nabla_\theta J(\theta)$ | 梯度     | "参数往哪个方向调，能让策略的成绩提升最多" |
| $\alpha$                  | 学习率   | "每一步走多大"——太大就震荡，太小就慢       |
| $+$                       | 梯度上升 | 注意是加号——我们要最大化，不是最小化       |

### 一次参数更新

假设参数 $\theta = [0.5,\ 0.3,\ -0.1]$，梯度 $\nabla_\theta J(\theta) = [0.1,\ -0.2,\ 0.05]$，学习率 $\alpha = 0.01$。更新过程逐分量写出：

$$
\begin{aligned}
\theta_0 &\leftarrow 0.5 + 0.01 \times 0.1 = 0.5 + 0.001 = 0.501, \\
\theta_1 &\leftarrow 0.3 + 0.01 \times (-0.2) = 0.3 - 0.002 = 0.298, \\
\theta_2 &\leftarrow -0.1 + 0.01 \times 0.05 = -0.1 + 0.0005 = -0.0995.
\end{aligned}
$$

更新后的参数 $\theta = [0.501,\ 0.298,\ -0.0995]$。每个分量都朝着梯度指示的方向移动了一小步。$\alpha$ 控制步长：$\alpha=0.01$ 时每步只移动千分之几，但累积很多轮后效果显著。

但 $\nabla_\theta J(\theta)$ 怎么算？目标函数里有一个期望 $\mathbb{E}$——理论上要求把所有可能的轨迹都跑一遍然后取平均。现实中可能的轨迹数量是天文数字，不可能全部跑遍。就好比想知道全校学生的平均身高——不可能量遍每一个人，但可以随机抽 100 个人来估计。抽 100 个人算出来的样本均值，就是对真实均值的**抽样估计**。策略梯度用的也是同一个思路：跑几条轨迹，用这几条轨迹的梯度平均，来估计真实的 $\nabla_\theta J(\theta)$。

## 策略梯度定理

这就是策略梯度定理出场的地方。1992 年，Williams 在 REINFORCE 论文中证明：那个看似无法计算的梯度 $\nabla_\theta J(\theta)$，可以被转化为一个可以用采样来估计的形式 [^1]。后来 Sutton 等人在 2000 年进一步推广和系统化了这一结果 [^2]。

这里的 $J$ 从回合起点计算折扣。设一条轨迹有 $T$ 步，$G_t=\sum_{k=t}^{T-1}\gamma^{k-t}r_k$ 把第 $t$ 步当作起点。要把这一步的贡献折算回回合起点，还要乘 $\gamma^t$。

$$\nabla_\theta J(\theta) = \mathbb{E}_{\tau\sim\pi_\theta} \left[ \sum_{t=0}^{T-1} \gamma^t \nabla_\theta \log \pi_\theta(a_t \mid s_t) \cdot G_t \right]$$

逐项认识：

| 符号                                        | 角色           | 含义                                           |
| ------------------------------------------- | -------------- | ---------------------------------------------- |
| $\nabla_\theta$                             | 求梯度         | "参数该往哪调"                                 |
| $\log \pi_\theta(a_t \| s_t)$               | 对数概率       | 在状态 $s_t$ 下，策略选择动作 $a_t$ 的对数概率 |
| $\nabla_\theta \log \pi_\theta(a_t \| s_t)$ | 对数概率的梯度 | "参数怎么调能改变这个动作被选中的概率"         |
| $G_t$                                       | 折扣回报       | 从第 $t$ 步开始累加，当前奖励的权重为 1        |
| $\gamma^t$                                  | 时间权重       | 把第 $t$ 步的贡献折算回回合起点                |
| 外层 $\mathbb{E}$                           | 期望           | "跑很多次取平均"——用采样来近似                 |

例如，$r_2$ 在 $G_1$ 中的权重是 $\gamma$。第 1 步再乘 $\gamma^1$，就得到目标函数里 $r_2$ 的权重 $\gamma^2$。当 $\gamma=1$ 时，每一步的外层权重都等于 1。

### 赌博机场景的梯度计算

用赌博机场景走一遍。两臂赌博机：A 臂赢率 30%，B 臂赢率 70%。策略只有一个参数 $\theta$（不妨认为 $\theta$ 越大，选 B 的概率越高），当前 $\pi_\theta(B|s) = 0.7$，$\pi_\theta(A|s) = 0.3$。

**轨迹 1：选了 B，奖励 = 1.0**

第一步，算对数概率：

$$
\log \pi_\theta(B|s) = \log(0.7) = -0.357.
$$

第二步，算对数概率的梯度。假设当前参数下 $\nabla_\theta \log \pi_\theta(B|s) = 0.5$（这个数值取决于具体的参数化方式，这里取一个具体值）。

第三步，乘以回报。赌博机只有一步，所以 $G_0 = r_0 = 1.0$：

$$
\nabla_\theta \log \pi_\theta(B|s) \cdot G_0 = 0.5 \times 1.0 = 0.5.
$$

梯度为正，参数更新 $\theta \leftarrow \theta + \alpha \times 0.5$。参数增大，$\pi_\theta(B|s)$ 随之增大——策略学会了"选 B 结果好，以后多选 B"。

**轨迹 2：选了 A，奖励 = 0**

$$
\log \pi_\theta(A|s) = \log(0.3) = -1.204.
$$

假设 $\nabla_\theta \log \pi_\theta(A|s) = -0.5$（选 A 和选 B 的梯度方向相反）。乘以回报 $G_0 = 0$：

$$
\nabla_\theta \log \pi_\theta(A|s) \cdot G_0 = (-0.5) \times 0 = 0.
$$

梯度为零，参数不更新。选了 A 但奖励为 0，策略既不鼓励也不惩罚这个动作。

**轨迹 3：选了 A，奖励 = 0.5**

$$
\nabla_\theta \log \pi_\theta(A|s) \cdot G_0 = (-0.5) \times 0.5 = -0.25.
$$

梯度为负，参数更新 $\theta \leftarrow \theta + \alpha \times (-0.25)$。参数减小，$\pi_\theta(B|s)$ 随之减小、$\pi_\theta(A|s)$ 随之增大——策略学到了"A 这次拿到了一些奖励，可以稍微多选 A"。但因为 A 的平均奖励远低于 B，多次采样后 B 的正梯度会累积压过 A，最终策略收敛到偏向 B。

### 3 步 episode 的梯度计算

考虑一个 CartPole 式的场景：3 步 episode，$\gamma=0.9$。

| 步骤 | 状态  | 动作       | 奖励      |
| ---- | ----- | ---------- | --------- |
| 0    | $s_0$ | $a_0$ = 右 | $r_0 = 1$ |
| 1    | $s_1$ | $a_1$ = 左 | $r_1 = 2$ |
| 2    | $s_2$ | $a_2$ = 右 | $r_2 = 3$ |

先计算每一步的累积回报 $G_t$。$G_2$ 只包含最后一步：

$$
G_2 = r_2 = 3.
$$

$G_1$ 从第 1 步累加到结束：

$$
G_1 = r_1 + \gamma r_2 = 2 + 0.9 \times 3 = 2 + 2.7 = 4.7.
$$

$G_0$ 从第 0 步累加到结束：

$$
G_0 = r_0 + \gamma r_1 + \gamma^2 r_2 = 1 + 0.9 \times 2 + 0.81 \times 3 = 1 + 1.8 + 2.43 = 5.23.
$$

假设每一步的对数概率梯度值为：

| 步骤 | $\log \pi_\theta(a_t \| s_t)$               | $\nabla_\theta \log \pi_\theta(a_t \| s_t)$ | $G_t$  |
| ---- | ------------------------------------------- | ------------------------------------------- | ------ |
| 0    | $\log \pi_\theta(\text{右}\mid s_0) = -0.4$ | $[0.3, -0.1]$                               | $5.23$ |
| 1    | $\log \pi_\theta(\text{左}\mid s_1) = -0.7$ | $[-0.2, 0.4]$                               | $4.7$  |
| 2    | $\log \pi_\theta(\text{右}\mid s_2) = -0.3$ | $[0.1, 0.2]$                                | $3$    |

先算出三步的权重 $\gamma^t G_t$，依次为 $5.23$、$0.9\times4.7=4.23$ 和 $0.9^2\times3=2.43$。把各步的对数概率梯度乘以相应权重，得到

$$
\begin{aligned}
\gamma^0 G_0 \nabla_\theta \log \pi_\theta(a_0\mid s_0) &= 5.23 \times [0.3, -0.1] = [1.569, -0.523], \\
\gamma^1 G_1 \nabla_\theta \log \pi_\theta(a_1\mid s_1) &= 4.23 \times [-0.2, 0.4] = [-0.846, 1.692], \\
\gamma^2 G_2 \nabla_\theta \log \pi_\theta(a_2\mid s_2) &= 2.43 \times [0.1, 0.2] = [0.243, 0.486].
\end{aligned}
$$

这一条轨迹提供的梯度估计为三者之和：

$$
\begin{aligned}
\sum_t \gamma^t G_t \nabla_\theta \log \pi_\theta(a_t\mid s_t)
&= [1.569 - 0.846 + 0.243,\ -0.523 + 1.692 + 0.486] \\
&= [0.966,\ 1.655].
\end{aligned}
$$

学习率取 $\alpha=0.01$ 时，这条轨迹给出的参数增量是 $0.01\times[0.966,1.655]=[0.00966,0.01655]$。多条独立轨迹的梯度估计可以按轨迹取平均。

### 对数导数技巧

为什么不直接写成 $\gamma^t \nabla_\theta \pi_\theta(a_t|s_t) \cdot G_t$，非要多一个 $\log$？

这是一个数学技巧，叫做**对数导数技巧**（Log-Derivative Trick）。根据链式法则：

$$\nabla_\theta \log \pi = \frac{\nabla_\theta \pi}{\pi}$$

这个"除以 $\pi$"的操作恰好抵消了期望计算中隐含的 $\pi$ 因子，让整个公式变得干净且可计算。从工程角度看，概率 $\pi$ 在 $(0, 1)$ 之间，直接对概率求梯度可能产生极小的数值，影响训练稳定性。$\log$ 把 $(0, 1)$ 映射到 $(-\infty, 0)$，梯度数值更稳定。

### 对数导数技巧的数值效果

取一个具体例子：$\pi_\theta(a|s) = 0.7$，假设参数微小扰动后 $\pi_\theta(a|s)$ 变为 $0.71$，则

$$
\nabla_\theta \pi_\theta(a|s) \approx 0.71 - 0.7 = 0.01.
$$

直接用概率梯度：

$$
\nabla_\theta \pi_\theta(a|s) = 0.01.
$$

对数导数技巧：

$$
\nabla_\theta \log \pi_\theta(a|s) = \frac{\nabla_\theta \pi_\theta(a|s)}{\pi_\theta(a|s)} = \frac{0.01}{0.7} = 0.0143.
$$

再考虑另一个动作 $\pi_\theta(a'|s) = 0.05$，同样扰动后变为 $0.06$：

$$
\nabla_\theta \pi_\theta(a'|s) = 0.01, \quad \nabla_\theta \log \pi_\theta(a'|s) = \frac{0.01}{0.05} = 0.2.
$$

两个动作的概率梯度相同（都是 $0.01$），但概率小的动作对数导数梯度是概率大的动作的 $0.2/0.0143 \approx 14$ 倍。这符合直觉：把一个 $5\%$ 概率的动作提升到 $6\%$，相对增幅是 $20\%$；把一个 $70\%$ 概率的动作提升到 $71\%$，相对增幅只有 $1.4\%$。除以 $\pi$ 相当于把绝对变化转化为相对变化，让不同概率量级的动作在梯度空间里有可比的尺度。

<details>
<summary>数学推导：从目标函数到策略梯度定理</summary>

目标函数的梯度需要对轨迹的概率分布求导：

$$\nabla_\theta J(\theta) = \nabla_\theta \sum_{\tau} P(\tau; \theta) \sum_{k=0}^{T-1}\gamma^k r_k(\tau)$$

其中 $\tau = (s_0, a_0, s_1, a_1, \ldots)$ 是一条轨迹，$P(\tau; \theta)$ 是策略产生轨迹 $\tau$ 的概率。梯度只能作用于 $P(\tau; \theta)$（奖励不依赖参数）：

$$\nabla_\theta J(\theta) = \sum_{\tau} \nabla_\theta P(\tau; \theta) \sum_{k=0}^{T-1}\gamma^k r_k(\tau)$$

关键一步：利用恒等式 $\nabla_\theta P = P \cdot \nabla_\theta \log P$：

$$\nabla_\theta J(\theta) = \sum_{\tau} P(\tau; \theta) \left( \nabla_\theta \log P(\tau; \theta) \right) \sum_{k=0}^{T-1}\gamma^k r_k(\tau)$$

假设初始分布 $\rho_0$、状态转移和奖励机制都与 $\theta$ 无关。轨迹概率可以写为 $P(\tau;\theta)=\rho_0(s_0)\prod_t\pi_\theta(a_t\mid s_t)P(s_{t+1}\mid s_t,a_t)$。取对数再求梯度，只剩下策略项。

$$\nabla_\theta \log P(\tau; \theta) = \sum_t \nabla_\theta \log \pi_\theta(a_t|s_t)$$

给定选动作前的历史 $h_t$，过去的奖励已经确定，而当前动作的对数概率梯度满足

$$
\mathbb{E}\!\left[\nabla_\theta\log\pi_\theta(a_t\mid s_t)\mid h_t\right]
=\nabla_\theta\sum_a\pi_\theta(a\mid s_t)=0.
$$

因此，过去的奖励与这一步的对数概率梯度相乘后，期望为零。第 $t$ 步只保留从这一步起的奖励，其权重为

$$
\sum_{k=t}^{T-1}\gamma^k r_k
=\gamma^t\sum_{k=t}^{T-1}\gamma^{k-t}r_k
=\gamma^t G_t.
$$

</details>

## REINFORCE 算法

策略梯度定理告诉了我们梯度的形式。**REINFORCE** 就是这个定理最朴素的实现——用[蒙特卡洛采样](../chapter03_mdp/dp-mc-td)来估计期望。算法流程：

1. 用当前策略 $\pi_\theta$ 跑完一个完整的 episode，记录每一步的状态、动作和奖励
2. 对每一步，计算从那一步到 episode 结束的累积回报 $G_t = \sum_{k=t}^{T-1} \gamma^{k-t} r_k$
3. 给每一步的回报乘上 $\gamma^t$，用采样来估计梯度 $\nabla_\theta J \approx \sum_t \gamma^t \nabla_\theta \log \pi_\theta(a_t|s_t) \cdot G_t$
4. 沿梯度方向更新参数：$\theta \leftarrow \theta + \alpha \nabla_\theta J$

在 PyTorch 中，第 $t$ 步对损失的贡献是

```python
loss_t = -(gamma ** t) * log_prob * G_t
```

一条完整轨迹只需要倒序遍历一次。$G_t$ 从未来向前递推，指数 $t$ 始终从本回合的第一步算起。

```python
# REINFORCE 核心（多步版本）
loss = 0.0
G_t = 0.0
for t in reversed(range(len(rewards))):
    G_t = rewards[t] + gamma * G_t
    loss = loss - (gamma ** t) * log_probs[t] * G_t

optimizer.zero_grad()
loss.backward()
optimizer.step()
```

### 一个完整 episode 的 REINFORCE 更新

沿用前面的 3 步 episode，$\gamma=0.9$：

| 步骤 | 状态  | 动作 | 奖励    | $\log \pi_\theta(a_t \| s_t)$ |
| ---- | ----- | ---- | ------- | ----------------------------- |
| 0    | $s_0$ | 右   | $r_0=1$ | $-0.4$                        |
| 1    | $s_1$ | 左   | $r_1=2$ | $-0.7$                        |
| 2    | $s_2$ | 右   | $r_2=3$ | $-0.3$                        |

**第一步：计算每步的累积回报 $G_t$。**

$G_2$ 从第 2 步到结束（只有 1 步）：

$$
G_2 = r_2 = 3.
$$

$G_1$ 从第 1 步到结束（2 步）：

$$
G_1 = r_1 + \gamma r_2 = 2 + 0.9 \times 3 = 2 + 2.7 = 4.7.
$$

$G_0$ 从第 0 步到结束（3 步）：

$$
G_0 = r_0 + \gamma r_1 + \gamma^2 r_2 = 1 + 0.9 \times 2 + 0.81 \times 3 = 1 + 1.8 + 2.43 = 5.23.
$$

汇总：

| 步骤 | $r_t$ | $G_t$ |
| ---- | ----- | ----- |
| 0    | 1     | 5.23  |
| 1    | 2     | 4.7   |
| 2    | 3     | 3     |

**第二步：计算梯度估计。**

自动微分会对每个动作的对数概率求导。用同一组权重 $5.23$、$4.23$ 和 $2.43$，将表中的对数概率代入损失函数，得到

$$
\begin{aligned}
\text{loss} &= -\sum_{t=0}^{2} \gamma^t \log \pi_\theta(a_t\mid s_t) G_t \\
&= -\bigl((-0.4)\times5.23+(-0.7)\times4.23+(-0.3)\times2.43\bigr) \\
&= 2.092 + 2.961 + 0.729 \\
&= 5.782.
\end{aligned}
$$

**第三步：反向传播与参数更新。**

反向传播时把采样得到的回报视为常量。`loss.backward()` 算出的梯度为

$$
\nabla_\theta \text{loss} = -\sum_t \gamma^t \nabla_\theta \log \pi_\theta(a_t|s_t) \cdot G_t.
$$

`optimizer.step()` 执行 $\theta \leftarrow \theta - \alpha \cdot \nabla_\theta \text{loss}$（PyTorch 默认梯度下降），负负得正：

$$
\theta \leftarrow \theta + \alpha \sum_t \gamma^t G_t \nabla_\theta \log \pi_\theta(a_t\mid s_t).
$$

**和实验代码对照。** 上式按回合求和。CartPole 实验把每步的损失等权平均，折扣只出现在 $G_t$ 中。对于 $\gamma<1$，省去外层的 $\gamma^t$ 会改变不同时刻的相对权重，甚至可能改变更新方向。若已按折扣访问分布采样，时间权重已体现在采样概率中。参见 [Is the Policy Gradient a Gradient?](https://arxiv.org/abs/1906.07073)。

例如，两步动作 $a_0,a_1$ 独立，每步都以概率 $p$ 取 1，否则取 0。设 $r_0=-3a_0$、$r_1=4a_1$、$\gamma=0.5$，那么 $J(p)=-3p+0.5\times4p=-p$，导数为 $-1$。漏掉外层折扣后，第二步的权重变成 1，期望更新方向就是 $-3+4=+1$。

### 一个最简例子 与 赌博机

在深入 CartPole 之前，先用一个极简场景理解 `loss = -log_prob * reward` 在做什么。

想象一台赌博机，两个摇臂：A 赢率 30%，B 赢率 70%。策略网络只有一个 Softmax 层，输出选择 A 和 B 的概率。训练的核心代码：

```python
probs = policy(state)
dist = torch.distributions.Categorical(probs)
action = dist.sample()          # 按概率随机选一个动作
log_prob = dist.log_prob(action)  # log π(a|s)

reward = pull_arm(action.item())  # 执行动作

loss = -log_prob * reward         # REINFORCE 核心
```

运行 300 个 episode 后，选择 B 的概率会从 0.5 附近逐渐爬升到 0.85–0.95——策略学会了"偏爱赢率高的动作"。但曲线不是平滑上升的，而是充满锯齿和波动。把学习率从 0.01 改成 0.1，策略会在 A 和 B 之间剧烈摇摆。

这就是 REINFORCE 的核心痛点——**高方差**。

## REINFORCE 的方差问题

$G_t$ 是从时刻 $t$ 到 episode 结束的累积回报——它包含了这段路径上的所有随机性。同一个动作，不同的采样轨迹可能给出截然不同的 $G_t$：

| 情况   | 实际发生了什么         | $G_t$ |
| ------ | ---------------------- | ----- |
| 好运气 | 后续每步都恰好拿了高分 | 很大  |
| 坏运气 | 后续每步都恰好拿了低分 | 很小  |

策略梯度用 $G_t$ 来判断"这个动作好不好"——但 $G_t$ 的波动意味着，**同一个好的动作可能因为运气差而被惩罚，同一个差的动作可能因为运气好而被奖励**。这就像用一次考试的成绩来判断一个学生的水平——考砸了不代表学得差，可能只是那天状态不好。

### 两条轨迹的梯度信号对比

回到赌博机场景：$\pi_\theta(B|s) = 0.7$，$\pi_\theta(A|s) = 0.3$。两次都选了 B（同一个动作），但后续运气不同。

**Episode 1：选 B，奖励 1.0（好结果）**

$$
\text{梯度项} = \nabla_\theta \log \pi_\theta(B|s) \times 1.0.
$$

梯度推高 $\pi_\theta(B|s)$。

**Episode 2：选 B，奖励 0.0（坏结果，运气差）**

$$
\text{梯度项} = \nabla_\theta \log \pi_\theta(B|s) \times 0.0 = 0.
$$

梯度信号为零，参数不变。

再看一个多步的例子。同一个 3 步 episode 结构，$\gamma=0.9$，策略在 $s_0$ 选了同一个动作"右"：

| Episode | $r_0$ | $r_1$ | $r_2$ | $G_0$                   | 梯度信号方向 |
| ------- | ----- | ----- | ----- | ----------------------- | ------------ |
| 1       | 1     | 2     | 3     | $1 + 1.8 + 2.43 = 5.23$ | 强正向       |
| 2       | 1     | 0     | 0     | $1 + 0 + 0 = 1$         | 弱正向       |

两次都在 $s_0$ 做了同样的动作"右"，$G_0$ 却相差 4 倍以上。Episode 1 会把 $\pi(\text{右}|s_0)$ 大幅推高，Episode 2 只会微弱推高。问题出在 $G_0$ 不只反映了"在 $s_0$ 选右好不好"，还包含了 $r_1$ 和 $r_2$ 的随机性——后面两步的奖励不是当前动作能控制的，但它们全部被算进了 $G_0$。

在赌博机实验中，这表现为训练曲线的锯齿和震荡。在更复杂的环境中（比如 CartPole），高方差会让训练更加不稳定——有时候策略学得很好，突然又被一次坏运气带偏。

## 离散与连续动作空间

本章实验用的是离散动作空间（选 A 或选 B、CartPole 左/右），但策略梯度定理对连续动作空间同样成立：

|                   | 离散动作空间              | 连续动作空间                                 |
| ----------------- | ------------------------- | -------------------------------------------- |
| 例子              | CartPole 左/右、LLM 选词  | 机器人关节角度、方向盘转角                   |
| 输出层            | Softmax（每个动作的概率） | 高斯分布参数（均值 $\mu$ 和标准差 $\sigma$） |
| 采样方式          | 按 Softmax 概率随机选     | 从 $\mathcal{N}(\mu, \sigma^2)$ 采样         |
| $\log \pi$ 的计算 | `log_softmax`             | 高斯分布的对数密度公式                       |

同一个策略梯度公式，换一个输出层就能从"左/右"切换到"连续力矩"。这就是策略梯度方法比 Value-Based 方法灵活的地方：DQN 的 $\arg\max$ 在连续空间中根本算不出来，而策略梯度直接对概率密度求梯度，天然适用于连续空间。

<details>
<summary>思考题：REINFORCE 和 Q-Learning 的更新有什么本质区别？</summary>

Q-Learning 更新的是价值函数 $Q(s,a)$（"这个动作值多少分"），策略是通过 $\arg\max Q$ 隐式得到的。REINFORCE 直接更新策略参数 $\theta$，跳过了 Q 值这一步。

这个区别带来两个关键后果：Q-Learning 是 off-policy 的（可以用旧数据反复训练），REINFORCE 是 on-policy 的（必须用当前策略的新数据）；经典表格 Q-Learning 和 DQN 通过枚举动作取最大值，而 REINFORCE 可以用连续概率分布直接参数化连续动作。

</details>

<details>
<summary>思考题：为什么 REINFORCE 要跑完整个 episode 才能更新？</summary>

因为 $G_t$ 需要从时刻 $t$ 到 episode 结束的所有奖励。不跑到终点，就不知道 $G_t$ 的完整值。这就像一部电影——不到最后一幕，无法给出公正的评价。

这也暗示了一个优化方向：如果能用一个更稳定的估计来替代 $G_t$，就不必等到 episode 结束才能更新。这个"更稳定的估计"从哪来？答案是第 3 章学的[价值函数](../chapter03_mdp/value-bellman)——用 $V(s)$ 作为基线，把"绝对回报"变成"相对回报"。这就是 [6.2 策略梯度的改进](./pg-improvements)和下一章 Actor-Critic 要做的事情。

</details>

REINFORCE 能工作，但高方差让它几乎不可用。好在策略梯度定理有一个奇妙的性质：可以在梯度估计中减去一个不依赖于动作的"基线"，既不改变梯度的期望方向，又能大幅降低方差。这将在 [6.2 策略梯度的改进](./pg-improvements) 展开。动手部分先跑 [摇骰子赌博机](./dice-game)，再把 REINFORCE 用到 [CartPole](./cartpole) 上。

---

[^1]: Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning. _Machine Learning_, 8(3-4), 229-256. [DOI](https://doi.org/10.1007/BF00992696)

[^2]: Sutton, R. S., et al. (1999). Policy gradient methods for reinforcement learning with function approximation. _Advances in Neural Information Processing Systems_, 12.
