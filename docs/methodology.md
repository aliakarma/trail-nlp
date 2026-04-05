# Methodology

## The TRAIL Multi-Objective Loss

TRAIL trains a model $f_\theta$ to minimise:

$$
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{task}} + \lambda_1 \mathcal{L}_{\text{align}} + \lambda_2 \mathcal{L}_{\text{calib}} + \lambda_3 \mathcal{L}_{\text{ent}}
$$

Each term addresses a distinct failure mode.

---

## Task Loss

Standard cross-entropy over labelled Saraiki examples:

$$
\mathcal{L}_{\text{task}}(\theta) = -\frac{1}{N}\sum_{i=1}^N \log [f_\theta(x_i^{\text{sr}})]_{y_i}
$$

---

## Cosine Alignment Loss

Penalises the cosine distance between paired Saraiki and English representations:

$$
\mathcal{L}_{\text{align}}(\theta) = \frac{1}{M}\sum_{i=1}^M \left(1 - \frac{h_\theta(x_i^{\text{sr}}) \cdot h_\theta(x_i^{\text{en}})}{\|h_\theta(x_i^{\text{sr}})\|\,\|h_\theta(x_i^{\text{en}})\|}\right)
$$

This requires only **positive pairs** — no negative sampling — making it suitable for small parallel corpora.

---

## MMCE Calibration Loss

ECE is non-differentiable. TRAIL uses the **Maximum Mean Calibration Error (MMCE)** as a differentiable surrogate (Kumar et al., 2018):

$$
\mathcal{L}_{\text{calib}}(\theta) = \left\|\frac{1}{N}\sum_{i=1}^N (\hat{p}_i - \mathbf{1}[\hat{y}_i = y_i])\,\phi(\hat{p}_i)\right\|_{\mathcal{H}}^2
$$

Using the Laplace kernel $k(a,b) = e^{-|a-b|/\sigma}$, $\sigma = 0.4$.

Gradients flow through $\hat{p}_i = \text{softmax}(\text{logits}).{\max}()$.

---

## Entropy Regulariser

Prevents overconfident probability collapse by maximising predictive entropy:

$$
\mathcal{L}_{\text{ent}}(\theta) = -\frac{1}{N}\sum_{i=1}^N \mathcal{H}(f_\theta(x_i^{\text{sr}})), \quad \mathcal{H}(p) = -\sum_k p_k \log p_k
$$

**Minimising** $\mathcal{L}_{\text{ent}}$ = **maximising** entropy = **penalising** overconfidence.

---

## Trust Index

$$
\text{TI}(f_\theta) = w_1 (1 - \text{ECE}) + w_2 \cdot \text{Consistency} + w_3 \cdot \text{Robustness}
$$

Default: equal weights $w_1 = w_2 = w_3 = \tfrac{1}{3}$. All components lie in $[0,1]$, so TI $\in [0,1]$.

---

## Trust-Gated Inference

$$
\text{Output}(x) = \begin{cases} \hat{y}_\theta(x) & \text{if } \hat{p}_\theta(x) \geq \tau \\ \texttt{[ABSTAIN]} & \text{otherwise} \end{cases}
$$

Threshold $\tau$ is calibrated on the validation set to achieve minimum coverage $\phi(\tau) \geq 0.80$.

---

## Theoretical Guarantee

**Proposition (Joint Calibration–Entropy Bound):** If $\mathcal{L}_{\text{calib}}(\theta) \leq \epsilon_c$ and $\mathcal{H}(f_\theta(x_i)) \geq H_{\min}$ for all $i$, then:

$$
\text{ECE} \leq \frac{\epsilon_c^{1/2}}{\hat{p}_{\min}} + (1 - m^*)
$$

where $m^* \in (1/K, 1)$ solves the maximum-entropy constraint at $\mathcal{H} = H_{\min}$.

**Implication:** Both terms must be controlled simultaneously. $\mathcal{L}_{\text{calib}}$ alone leaves the second term unbounded; $\mathcal{L}_{\text{ent}}$ alone leaves $\epsilon_c$ unbounded. The joint bound is strictly tighter than either alone.
