# D.3.4 策略梯度、Taylor 与 GRPO 推导

> **前置知识**：[D.3.2 策略梯度与优势函数](./calculus-policy-gradient)——你需要知道策略梯度的基本形式。

---

## 对数导数技巧如何推出策略梯度

前面我们一直在用策略梯度的结论，现在来看看它是怎么推导出来的。直接对策略概率 $\pi_\theta(a\mid s)$ 求梯度往往不好算——$\pi$ 是由 softmax 等复杂函数生成的，梯度表达式很繁。**对数导数技巧**就是把难算的 $\nabla_\theta \pi$ 转换成好算的 $\pi \cdot \nabla_\theta \log \pi$，从而让梯度可以用采样的方式估计，而不需要知道环境的转移概率。策略梯度最常见的形式就是由这个技巧推导出来的：

$$
\nabla_\theta J(\theta)
=\mathbb{E}_{\tau\sim\pi_\theta}\left[\sum_{t=0}^{T-1}
\gamma^t G_t\nabla_\theta\log\pi_\theta(a_t\mid s_t)\right].
$$

这里 $J(\theta)=\mathbb E[G_0]$，$G_t=\sum_{k=t}^{T-1}\gamma^{k-t}r_k$。期望涵盖整条轨迹，外层 $\gamma^t$ 把第 $t$ 步的贡献折算到回合起点。先看对数导数恒等式。

$$
\nabla_\theta \log \pi_\theta(a\mid s)
=
\frac{\nabla_\theta \pi_\theta(a\mid s)}
{\pi_\theta(a\mid s)}.
$$

两边乘以 $\pi_\theta(a\mid s)$，就得到一个等价但更好用的形式：

$$
\nabla_\theta \pi_\theta(a\mid s)
=
\pi_\theta(a\mid s)\nabla_\theta\log\pi_\theta(a\mid s).
$$

先看一次决策怎样影响后续奖励。设初始状态分布、环境转移和奖励机制都与 $\theta$ 无关，终点价值 $V_T^\pi=0$。记 $\pi=\pi_\theta$，在第 $t$ 步对离散动作求平均，得到

$$
V_t^\pi(s)=\sum_a \pi_\theta(a\mid s)Q_t^\pi(s,a).
$$

即使当前动作已经给定，后续动作仍由策略选择。因此 $Q_t^\pi$ 通常也随 $\theta$ 而变。用乘积法则求导，得到两项。

$$
\nabla_\theta V_t^\pi(s)
=\underbrace{\sum_a \nabla_\theta\pi_\theta(a\mid s)Q_t^\pi(s,a)}_{g_t(s)}
+\sum_a\pi_\theta(a\mid s)\nabla_\theta Q_t^\pi(s,a).
$$

第一项 $g_t(s)$ 表示当前动作概率改变带来的贡献。第二项要沿着后续状态继续展开。由贝尔曼方程可得

$$
\begin{aligned}
Q_t^\pi(s,a)&=\mathbb E[r_t+\gamma V_{t+1}^\pi(s_{t+1})\mid s_t=s,a_t=a],\\
\nabla_\theta Q_t^\pi(s,a)&=\gamma\mathbb E[\nabla_\theta V_{t+1}^\pi(s_{t+1})\mid s_t=s,a_t=a].
\end{aligned}
$$

代回去，对当前策略选出的动作取平均，得到一个可以逐步展开的递推式。

$$
\nabla_\theta V_t^\pi(s)
=g_t(s)+\gamma\,\mathbb E_\pi[\nabla_\theta V_{t+1}^\pi(s_{t+1})\mid s_t=s].
$$

从初始状态开始展开，每往后一步就多乘一个 $\gamma$，直到终点的梯度为零。再对 $g_t$ 使用对数导数技巧，就得到 [Sutton 等人的策略梯度定理](https://papers.nips.cc/paper/1999/file/464d828b85b0bed98e80ade0a5c43b0f-Paper.pdf#page=6) 的有限回合形式。

$$
\begin{aligned}
\nabla_\theta J(\theta)
&=\mathbb E_\pi\left[\sum_{t=0}^{T-1}\gamma^t g_t(s_t)\right]\\
&=\mathbb E_\pi\left[\sum_{t=0}^{T-1}\gamma^t
\nabla_\theta\log\pi_\theta(a_t\mid s_t)Q_t^\pi(s_t,a_t)\right].
\end{aligned}
$$

用两步例子检查第二项。第一步奖励为零，两个动作都到达同一状态。第二步以概率 $p$ 得 1 分，否则得 0 分。取 $\gamma=0.9$，第一步两个动作的价值都是 $0.9p$，于是 $g_0=0$。若忽略后续策略的影响，梯度就会算成零。实际 $J(p)=0.9p$，导数为 $0.9$，全部来自第二步。

给定状态和动作，$G_t$ 的条件期望正是 $Q_t^\pi$，这解释了开头的回报写法。减去与当前动作无关的基线后，可以用一条轨迹的优势估计计算更新方向。

$$
\widehat g=\sum_{t=0}^{T-1}\gamma^t
\nabla_\theta\log\pi_\theta(a_t\mid s_t)\hat A_t.
$$

实现时把采样回报视为常量，只对动作的对数概率求导。后续策略的影响已经计入各时刻的求和。

---

## Taylor 展开、Hessian 与 PPO 的二阶直觉

梯度下降只看一阶导数——"当前位置的斜率"，然后沿斜率方向走一步。但如果步子走得太大，一阶近似就会失准：你以为还在上坡，其实已经过了山顶开始下坡了。**Taylor 展开**就是用来分析"步子走多大时一阶近似还靠谱"的工具。一阶展开只看斜率，二阶展开额外考虑曲率（弯不弯、往哪个方向弯）。PPO 和 TRPO 背后的"信任域"思想，正是担心参数更新过大时一阶近似不再可靠——Taylor 展开帮助我们从数学上理解这件事。

$$
f(x+h)\approx f(x)+f'(x)h.
$$

看一个数字例子。令：

$$
f(x)=x^2,\qquad x=3,\qquad h=0.1.
$$

真实值是：

$$
f(3.1)=9.61.
$$

一阶近似是：

$$
f(3)+f'(3)h=9+6\times0.1=9.6.
$$

已经很接近了，差了 $0.01$。二阶 Taylor 展开再加上一个曲率修正项：

$$
f(x+h)\approx f(x)+f'(x)h+\frac{1}{2}f''(x)h^2.
$$

对 $f(x)=x^2$，$f''(x)=2$，所以：

$$
9+6\times0.1+\frac{1}{2}\times2\times0.1^2=9.61.
$$

多变量时，二阶项中的 $f''$ 变成了 Hessian 矩阵 $H$（它记录了函数在每个方向上的弯曲程度）：

$$
f(\theta+\Delta\theta)
\approx
f(\theta)
\nabla f(\theta)^\top\Delta\theta
\frac{1}{2}\Delta\theta^\top H\Delta\theta.
$$

PPO 和 TRPO 背后的"信任域"思想，正是担心参数更新过大时，一阶近似不再可靠，二阶曲率项开始变得重要——此时如果还按一阶信息走大步，可能会把策略搞坏。

对 PPO 的概率比：

$$
r_t(\theta)=
\frac{\pi_\theta(a_t\mid s_t)}
{\pi_{\theta_{old}}(a_t\mid s_t)},
$$

在 $\theta_{old}$ 附近展开：

$$
r_t(\theta)
\approx
1
+\nabla_\theta r_t^\top(\theta-\theta_{old})
+\frac{1}{2}(\theta-\theta_{old})^\top
\nabla_\theta^2 r_t
(\theta-\theta_{old}).
$$

这里三项分别是：

| 项     | 含义                           |
| ------ | ------------------------------ |
| $1$    | 新旧策略相同时，概率比为 $1$   |
| 一阶项 | 小步更新带来的线性变化         |
| 二阶项 | 步子变大后，曲率带来的额外变化 |

PPO 的裁剪虽然没有显式去算 Hessian，但它通过限制 $r_t(\theta)$ 的范围，间接避免了高阶项失控带来的风险。

---

## GRPO 的组归一化

前面讲了策略梯度、PPO 裁剪和 Taylor 展开，这些方法都需要一个优势估计 $\hat{A}_t$。传统方法（如 PPO）用训练好的 Critic 网络来估计优势，但 Critic 网络本身也需要训练，增加了工程复杂度。**GRPO 的核心想法是：不用 Critic，改用"同组回答之间的相对比较"来构造优势。** 想象老师批改一道开放题：四个学生的得分放在一起，高于平均的给正向信号，低于平均的给负向信号，不用额外请一个"标准分评判员"。具体来说，假设同一个 prompt 采样 4 个回答，奖励分别是：

$$
r=[2,4,6,8].
$$

均值是：

$$
\mu=\frac{2+4+6+8}{4}=5.
$$

标准差是：

$$
\sigma=
\sqrt{
\frac{(2-5)^2+(4-5)^2+(6-5)^2+(8-5)^2}{4}
}
=\sqrt{5}.
$$

第 4 个回答的标准化优势是：

$$
\hat{A}_4=\frac{8-5}{\sqrt{5}}\approx1.34.
$$

一般形式是：

$$
\hat{A}_i=\frac{r_i-\mu}{\sigma}.
$$

整个计算分两步：

1. 减去均值：判断这个回答比组内平均好还是差。
2. 除以标准差：把不同题目的奖励尺度拉平——有的题分数天然偏高，有的偏低，除以标准差后就可以跨题比较。

GRPO 之所以能省掉传统 PPO 里的 Critic 网络，正是因为它用组内相对比较来构造 baseline。它不关心”这个回答绝对多少分”，只关心”这个回答在同组里排得怎么样”。

---

## 小结

本篇介绍了三个推导工具：

| 工具          | 核心公式                                         | 作用                            |
| ------------- | ------------------------------------------------ | ------------------------------- |
| 对数导数技巧  | $\nabla\pi = \pi\nabla\log\pi$                   | 把概率梯度改成可采样的 log 形式 |
| Taylor 展开   | $f(x+h)\approx f(x)+f'(x)h+\frac{1}{2}f''(x)h^2$ | 理解 PPO 信任域和裁剪的二阶直觉 |
| GRPO 组归一化 | $\hat{A}_i=(r_i-\mu)/\sigma$                     | 用组内相对比较替代 Critic       |

这三个工具分别对应策略梯度的推导骨架、更新幅度的理论依据、以及不用 Critic 的替代方案。下一篇把它们整理成完整的公式速查表。

> **下一篇**：[D.3.5 强化学习优化公式汇总](./calculus-advanced-formulas)——集中整理 PG、DQN、GAE、PPO 与 GRPO 的公式。
