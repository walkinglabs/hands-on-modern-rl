---
title: D.3.4 Derivation Tools
---

# D.3.4 Policy Gradient, Taylor, and GRPO Derivations

> **Prerequisite**: [D.3.2 Policy Gradients and Advantage Functions](./calculus-policy-gradient). You need to know the basic form of the policy gradient.

---

## How the Log-Derivative Trick Leads to Policy Gradients

So far, we have been using the conclusion of policy gradients. Now let us see how it is derived. Directly taking the gradient of the policy probability $\pi_\theta(a\mid s)$ is often inconvenient: $\pi$ may be produced by complicated functions such as softmax, making the gradient expression cumbersome. The **log-derivative trick** converts the difficult $\nabla_\theta \pi$ into the easier $\pi \cdot \nabla_\theta \log \pi$, so the gradient can be estimated by sampling without knowing the environment transition probabilities. The most common form of the policy gradient is derived from this trick:

$$
\nabla_\theta J(\theta)
=\mathbb{E}_{\tau\sim\pi_\theta}\left[\sum_{t=0}^{T-1}
\gamma^t G_t\nabla_\theta\log\pi_\theta(a_t\mid s_t)\right].
$$

Here $J(\theta)=\mathbb E[G_0]$ and $G_t=\sum_{k=t}^{T-1}\gamma^{k-t}r_k$. The expectation covers whole trajectories. The outer factor $\gamma^t$ discounts the contribution at step $t$ back to the start. First recall the log-derivative identity.

$$
\nabla_\theta \log \pi_\theta(a\mid s)
=
\frac{\nabla_\theta \pi_\theta(a\mid s)}
{\pi_\theta(a\mid s)}.
$$

Multiplying both sides by $\pi_\theta(a\mid s)$ gives an equivalent but more useful form:

$$
\nabla_\theta \pi_\theta(a\mid s)
=
\pi_\theta(a\mid s)\nabla_\theta\log\pi_\theta(a\mid s).
$$

To see how a decision affects later rewards, assume the initial state distribution, transitions, and reward mechanism are independent of $\theta$, with $V_T^\pi=0$. Write $\pi=\pi_\theta$. Averaging over discrete actions at step $t$ gives

$$
V_t^\pi(s)=\sum_a \pi_\theta(a\mid s)Q_t^\pi(s,a).
$$

Even when the current action is fixed, the policy chooses later actions. Thus $Q_t^\pi$ generally depends on $\theta$. The product rule gives two terms.

$$
\nabla_\theta V_t^\pi(s)
=\underbrace{\sum_a \nabla_\theta\pi_\theta(a\mid s)Q_t^\pi(s,a)}_{g_t(s)}
+\sum_a\pi_\theta(a\mid s)\nabla_\theta Q_t^\pi(s,a).
$$

The first term $g_t(s)$ accounts for changes in the current action probabilities. The second carries the effect of future decisions. The Bellman equation gives

$$
\begin{aligned}
Q_t^\pi(s,a)&=\mathbb E[r_t+\gamma V_{t+1}^\pi(s_{t+1})\mid s_t=s,a_t=a],\\
\nabla_\theta Q_t^\pi(s,a)&=\gamma\mathbb E[\nabla_\theta V_{t+1}^\pi(s_{t+1})\mid s_t=s,a_t=a].
\end{aligned}
$$

Substitute this expression and average over actions drawn from the current policy. This gives a recursion over time.

$$
\nabla_\theta V_t^\pi(s)
=g_t(s)+\gamma\,\mathbb E_\pi[\nabla_\theta V_{t+1}^\pi(s_{t+1})\mid s_t=s].
$$

Starting from the initial distribution, each step contributes one more factor of $\gamma$. The terminal gradient is zero. Apply the log-derivative identity to $g_t$ to obtain the finite-episode form of the [policy gradient theorem of Sutton et al.](https://papers.nips.cc/paper/1999/file/464d828b85b0bed98e80ade0a5c43b0f-Paper.pdf#page=6).

$$
\begin{aligned}
\nabla_\theta J(\theta)
&=\mathbb E_\pi\left[\sum_{t=0}^{T-1}\gamma^t g_t(s_t)\right]\\
&=\mathbb E_\pi\left[\sum_{t=0}^{T-1}\gamma^t
\nabla_\theta\log\pi_\theta(a_t\mid s_t)Q_t^\pi(s_t,a_t)\right].
\end{aligned}
$$

Check the second term in a two-step episode. The first reward is zero and either action leads to the same state. The second action earns 1 with probability $p$ and 0 otherwise. With $\gamma=0.9$, both first-step actions have value $0.9p$, so $g_0=0$. Ignoring later decisions would give a zero gradient. In fact $J(p)=0.9p$ and its derivative is $0.9$, entirely from the second step.

The conditional expectation of $G_t$ given the state and action is $Q_t^\pi$, which gives the opening formula. After subtracting an action-independent baseline, we can estimate an update from a single trajectory using advantages.

$$
\widehat g=\sum_{t=0}^{T-1}\gamma^t
\nabla_\theta\log\pi_\theta(a_t\mid s_t)\hat A_t.
$$

In the sampled loss, treat returns as constants and differentiate the log probabilities. The sum over time already accounts for the influence of later decisions.

---

## Taylor Expansion, the Hessian, and PPO's Second-Order Intuition

Gradient descent looks only at the first derivative, the slope at the current position, and then takes one step along that slope. But if the step is too large, the first-order approximation becomes unreliable: you may think you are still climbing uphill, while in fact you have already passed the summit and started descending. **Taylor expansion** is the tool for analyzing how large a step can be before the first-order approximation stops being trustworthy. A first-order expansion looks only at slope; a second-order expansion also considers curvature, meaning how the function bends and in which direction. The trust-region idea behind PPO and TRPO comes from the concern that when parameter updates are too large, first-order approximations are no longer reliable. Taylor expansion helps us understand this mathematically.

$$
f(x+h)\approx f(x)+f'(x)h.
$$

Consider a numerical example. Let

$$
f(x)=x^2,\qquad x=3,\qquad h=0.1.
$$

The true value is

$$
f(3.1)=9.61.
$$

The first-order approximation is

$$
f(3)+f'(3)h=9+6\times0.1=9.6.
$$

It is already close, with an error of $0.01$. A second-order Taylor expansion adds a curvature correction term:

$$
f(x+h)\approx f(x)+f'(x)h+\frac{1}{2}f''(x)h^2.
$$

For $f(x)=x^2$, $f''(x)=2$, so

$$
9+6\times0.1+\frac{1}{2}\times2\times0.1^2=9.61.
$$

In the multivariable case, the $f''$ in the second-order term becomes the Hessian matrix $H$, which records how the function curves in each direction:

$$
f(\theta+\Delta\theta)
\approx
f(\theta)
\nabla f(\theta)^\top\Delta\theta
\frac{1}{2}\Delta\theta^\top H\Delta\theta.
$$

The trust-region idea behind PPO and TRPO is exactly the concern that when parameter updates are too large, first-order approximations are no longer reliable and the second-order curvature term begins to matter. If we still take large steps based only on first-order information, we may damage the policy.

For the PPO probability ratio

$$
r_t(\theta)=
\frac{\pi_\theta(a_t\mid s_t)}
{\pi_{\theta_{old}}(a_t\mid s_t)},
$$

expand around $\theta_{old}$:

$$
r_t(\theta)
\approx
1
+\nabla_\theta r_t^\top(\theta-\theta_{old})
+\frac{1}{2}(\theta-\theta_{old})^\top
\nabla_\theta^2 r_t
(\theta-\theta_{old}).
$$

The three terms mean:

| Term              | Meaning                                               |
| ----------------- | ----------------------------------------------------- |
| $1$               | When the new and old policies match, the ratio is $1$ |
| First-order term  | Linear change caused by a small update                |
| Second-order term | Extra change from curvature after the step grows      |

Although PPO clipping does not explicitly compute the Hessian, it indirectly avoids the risk of uncontrolled higher-order terms by restricting the range of $r_t(\theta)$.

---

## Group Normalization in GRPO

We have discussed policy gradients, PPO clipping, and Taylor expansion. All of these methods need an advantage estimate $\hat{A}_t$. Traditional methods such as PPO use a trained Critic network to estimate the advantage, but the Critic itself also has to be trained, which adds engineering complexity. **The core idea of GRPO is to avoid the Critic and instead construct advantages through relative comparison among answers in the same group.** Imagine a teacher grading an open-ended problem: put four students' scores together, give positive signals to answers above the group average, and negative signals to answers below the group average. There is no need for an additional "standard-score judge". Concretely, suppose the same prompt samples four answers with rewards

$$
r=[2,4,6,8].
$$

The mean is

$$
\mu=\frac{2+4+6+8}{4}=5.
$$

The standard deviation is

$$
\sigma=
\sqrt{
\frac{(2-5)^2+(4-5)^2+(6-5)^2+(8-5)^2}{4}
}
=\sqrt{5}.
$$

The standardized advantage of the fourth answer is

$$
\hat{A}_4=\frac{8-5}{\sqrt{5}}\approx1.34.
$$

The general form is

$$
\hat{A}_i=\frac{r_i-\mu}{\sigma}.
$$

The whole calculation has two steps:

1. Subtract the mean: decide whether this answer is better or worse than the group average.
2. Divide by the standard deviation: put rewards from different questions onto a comparable scale. Some questions naturally produce higher scores and some lower scores; after dividing by the standard deviation, they can be compared across questions.

GRPO can remove the traditional PPO Critic because it constructs the baseline from relative comparison within the group. It does not care about the absolute score of an answer; it cares about where that answer ranks within its group.

---

## Summary

This page introduced three derivation tools:

| Tool                     | Core formula                                     | Role                                                                   |
| ------------------------ | ------------------------------------------------ | ---------------------------------------------------------------------- |
| Log-derivative trick     | $\nabla\pi = \pi\nabla\log\pi$                   | Turns probability gradients into sampleable log form                   |
| Taylor expansion         | $f(x+h)\approx f(x)+f'(x)h+\frac{1}{2}f''(x)h^2$ | Explains PPO trust regions and clipping through second-order intuition |
| GRPO group normalization | $\hat{A}_i=(r_i-\mu)/\sigma$                     | Replaces the Critic with relative comparison inside a group            |

These three tools correspond to the derivation skeleton of policy gradients, the theoretical basis for limiting update size, and an alternative to using a Critic. The next page organizes them into a complete formula reference.

> **Next**: [D.3.5 Complete Optimization Formulas](./calculus-advanced-formulas), a formula reference for PG, DQN, GAE, PPO, and GRPO.
