# PS0 — Part A: ML as You Need It (Complete Solutions)

This document contains step-by-step solutions to all 8 pen-and-paper problems from `PS0_ML_as_you_need_it.pdf`.

---

## 1. Neural Networks

### Problem 1

The target function $f(x)$ is a piecewise-linear "tent" function:
$$f(x) = \begin{cases} 0 & x \le 0 \\ x & 0 \le x \le 1 \\ 2 - x & 1 \le x \le 2 \\ 0 & x \ge 2 \end{cases}$$

This can be expressed with ReLU units as $f(x) = \text{ReLU}(x) - 2\,\text{ReLU}(x - 1) + \text{ReLU}(x - 2)$, with bends at $x = 0, 1, 2$ and slope changes of $+1, -2, +1$ respectively.

**Correct networks: (B) and (D).**

- **(A) Incorrect:** Its hidden units bend at $x = 0, -1, -2$ (because the biases are $0, +1, +2$), shifting the tent to $[-2, 0]$ instead of $[0, 2]$ (e.g., at $x = -1$, $y = 1 \neq 0$).
- **(B) Correct:** It computes $y = \text{ReLU}(x) - 2\,\text{ReLU}(x - 1) + \text{ReLU}(x - 2)$, which matches $f(x)$ for every real $x$.
- **(C) Incorrect:** The middle output weight is $-1$ instead of $-2$, so after $x = 1$ the slope becomes $0$ (staying at $y = 1$ on $[1, 2]$) and then increases with slope $+1$ for $x \ge 2$.
- **(D) Correct:** Since $\text{ReLU}(2z) = 2\,\text{ReLU}(z)$ for all $z$, it computes $y = 0.5\cdot 2\,\text{ReLU}(x) - 1\cdot 2\,\text{ReLU}(x - 1) + 0.5\cdot 2\,\text{ReLU}(x - 2) = \text{ReLU}(x) - 2\,\text{ReLU}(x - 1) + \text{ReLU}(x - 2) = f(x)$ for all $x$.

---

### Problem 2

Given $h = \phi(2x + 1)$ and $y = -3h + 4$:

**(a)** With $\phi(z) = z$:
$$y = -3(2x + 1) + 4 = -6x - 3 + 4 = -6x + 1$$
Thus the network collapses to a single line $y = ax + b$ with **$a = -6$** and **$b = 1$**.

**(b)** With $\phi = \text{ReLU}$:
| $x$ | $2x + 1$ | $h = \text{ReLU}(2x + 1)$ | ReLU output $y = -3h + 4$ | Linear output $y = -6x + 1$ | Comparison |
|---:|---:|---:|---:|---:|:---|
| $-1$ | $-1$ | $0$ | $4$ | $7$ | Different ($4 \neq 7$) |
| $0$ | $1$ | $1$ | $1$ | $1$ | Identical |
| $1$ | $3$ | $3$ | $-5$ | $-5$ | Identical |

**(c)** They give identical outputs whenever $2x + 1 \ge 0$, i.e., **$x \ge -0.5$** ($x \ge -\tfrac{1}{2}$). For all other $x$ (**$x < -0.5$**), $h = 0$, so the ReLU network outputs the constant **$y = 4$**.

**(d)** Without a nonlinear activation between layers, any stack of linear layers collapses mathematically into a single linear function, making depth useless for learning nonlinear relationships.

---

## 2. Gradient Descent

### Problem 3

Minimizing $L(w) = w^2$ from $w_0 = 4$ with $w_{t+1} = w_t - \eta L'(w_t)$:

**(a)** Since $L'(w) = 2w$:
$$w_{t+1} = w_t - \eta (2w_t) = (1 - 2\eta) w_t$$

**(b)** Matching plots to learning rates using $w_t = (1 - 2\eta)^t \cdot 4$:
- **Plot (i) $\leftrightarrow \eta = 1.1$**: $1 - 2\eta = -1.2$, giving oscillating divergence ($4, -4.8, 5.76, -6.91, 8.29, -9.95$).
- **Plot (ii) $\leftrightarrow \eta = 0.1$**: $1 - 2\eta = 0.8$, giving smooth monotonic decay toward $0$ ($4, 3.2, 2.56, 2.05, 1.64, 1.31$).
- **Plot (iii) $\leftrightarrow \eta = 1.0$**: $1 - 2\eta = -1.0$, giving constant-amplitude oscillation ($4, -4, 4, -4, 4, -4$).
- **Plot (iv) $\leftrightarrow \eta = 0.5$**: $1 - 2\eta = 0.0$, jumping directly to the minimum in one step ($4, 0, 0, 0, 0, 0$).

**(c)** Among the four rates, **$\eta = 0.1$** and **$\eta = 0.5$** converge to $w = 0$. In general, $(1 - 2\eta)^t \to 0$ if and only if $|1 - 2\eta| < 1$, which is **$0 < \eta < 1$**.

**(d)** In Plot (iii) ($\eta = 1.0$), each step jumps across the minimum $w = 0$ by twice the current distance ($w_{t+1} = -w_t$), landing on the exact opposite side of the parabola at the same height, so it oscillates forever between $+4$ and $-4$.

---

### Problem 4

Data points: $(1, 2)$ and $(3, 4)$. Loss: $L(w, b) = \frac{1}{2}\sum_{i=1}^2 (w x_i + b - y_i)^2$. Start at $(w, b) = (0, 0)$ with $\eta = 0.05$.

**(a)** Initial loss:
$$L(0, 0) = \frac{1}{2}\left[(0 - 2)^2 + (0 - 4)^2\right] = \frac{1}{2}(4 + 16) = \mathbf{10}$$

**(b)** Gradients at $(0, 0)$:
$$\frac{\partial L}{\partial w} = (0 - 2)(1) + (0 - 4)(3) = -2 - 12 = \mathbf{-14}$$
$$\frac{\partial L}{\partial b} = (0 - 2) + (0 - 4) = \mathbf{-6}$$

**(c)** One gradient descent step:
$$w_{\text{new}} = 0 - 0.05(-14) = \mathbf{0.7}, \qquad b_{\text{new}} = 0 - 0.05(-6) = \mathbf{0.3}$$

**(d)** New loss at $(0.7, 0.3)$:
- Prediction at $x = 1$: $\hat{y}_1 = 0.7(1) + 0.3 = 1.0 \implies \text{residual } r_1 = 1.0 - 2 = -1.0$
- Prediction at $x = 3$: $\hat{y}_2 = 0.7(3) + 0.3 = 2.4 \implies \text{residual } r_2 = 2.4 - 4 = -1.6$
$$L(0.7, 0.3) = \frac{1}{2}\left[(-1.0)^2 + (-1.6)^2\right] = \frac{1}{2}(1.0 + 2.56) = \mathbf{1.78}$$
The loss decreased sharply from $10$ to $1.78$.

If we had **added** the gradient instead of subtracting it, we would move to $(w, b) = (-0.7, -0.3)$, giving residuals $-3.0$ and $-6.4$ and a much larger loss $L(-0.7, -0.3) = \frac{1}{2}(9 + 40.96) = \mathbf{24.98} > 10$, because the gradient points in the direction of steepest *increase* of the loss.

---

## 3. Loss Functions

### Problem 5

**(a)**
- **Curve 1 (solid):** Squared error $r^2$ (smooth parabola, steeper growth for $|r| > 1$).
- **Curve 2 (dashed):** Absolute error $|r|$ (V-shaped, linear growth with constant slope $\pm 1$).

**(b)** For the dataset $\{1, 2, 3, 4, 100\}$:
- **MSE minimizer (mean):** $c = \frac{1 + 2 + 3 + 4 + 100}{5} = \mathbf{22}$.
- **MAE minimizer (median):** $c = \mathbf{3}$.

**(c)** **Squared error ($r^2$)** is far more sensitive to the outlier $100$. Because the solid curve $r^2$ bends steeply upward (quadratic growth) as $|r|$ grows, a single large residual produces an enormous penalty and pulls the optimal prediction $c$ all the way to $22$. By contrast, the dashed curve $|r|$ grows linearly with a constant slope of $1$, so the outlier has bounded influence and the optimal prediction stays at the median $3$.

---

### Problem 6

Three patients all have true label $y = 1$, threshold $p \ge 0.5$:
- Model A: $p = [0.51, 0.51, 0.51] \implies \hat{y} = [1, 1, 1]$
- Model B: $p = [0.99, 0.99, 0.49] \implies \hat{y} = [1, 1, 0]$

**(a) Accuracy:**
- **Model A:** $3/3 = \mathbf{100\%}$ ($1.000$)
- **Model B:** $2/3 \approx \mathbf{66.7\%}$ ($0.667$)

**(b) Mean cross-entropy loss:**
- **Model A:** $\frac{0.673 + 0.673 + 0.673}{3} = \mathbf{0.673}$
- **Model B:** $\frac{0.010 + 0.010 + 0.713}{3} = \frac{0.733}{3} \approx \mathbf{0.244}$

**(c)** **Model A** has higher accuracy ($100\%$ vs. $66.7\%$), while **Model B** has lower cross-entropy loss ($0.244$ vs. $0.673$). Accuracy applies a hard $0.5$ threshold and ignores how confident the probabilities are, so it treats barely-right predictions ($0.51$) the same as confident ones ($0.99$). Cross-entropy evaluates the continuous probability calibration, heavily rewarding Model B's confident $0.99$ predictions while penalizing Model A's near-random $0.51$ uncertainty almost as harshly as Model B's narrow $0.49$ miss.

**(d)** As $p \to 0^+$, $-\ln p \to \mathbf{+\infty}$ (infinite / undefined loss at $p = 0$). This shows that cross-entropy imposes an unbounded penalty on completely overconfident wrong predictions, strongly discouraging models from assigning zero probability to possible events.

---

## 4. Basic Ideas of Machine Learning

### Problem 7

**(a)** Choose **degree 4**, because it achieves the lowest validation error ($\approx 3.0$). We do not choose degree 9 (which has the lowest training error, near $0$) because training error only measures fit on the training set; degree 9 has very high validation error ($\approx 9.0$) and fails to generalize.

**(b)**
- **Degree 1 — Underfitting:** A degree-1 polynomial is too simple (high bias) to capture the true underlying curve, resulting in high error on both training and validation sets.
- **Degree 9 — Overfitting:** A degree-9 polynomial is too complex (high variance) and memorizes noise in the training data, achieving near-zero training error but very high validation error.

**(c)** Because the validation set was used to compare and select the winning model (degree 4), the validation error can be optimistically biased by selection; evaluating once on a third, untouched test set gives an unbiased estimate of real-world generalization performance.

---

### Problem 8

Training points:
- Healthy ($\circ$): $(1, 1),\ (0.8, 2.5),\ (1.5, 2.2),\ (2, 1.4)$
- Ill ($\times$): $(3, 4.5),\ (4, 4.2),\ (3.5, 3.0),\ (4.5, 2.8)$

**(a)**
- **Correct lines:** **(A) $x_1 + x_2 = 5$** (all circles have $x_1 + x_2 \le 3.7 < 5$; all crosses have $x_1 + x_2 \ge 6.5 > 5$) and **(C) $x_1 = 2.8$** (all circles have $x_1 \le 2 < 2.8$; all crosses have $x_1 \ge 3 > 2.8$).
- **Wrong lines:**
  - **(B) $x_2 = 3.2$:** Misclassifies the ill point **$(3.5, 3.0)$** (and also $(4.5, 2.8)$), which lies below $x_2 = 3.2$ on the healthy side.
  - **(D) $x_2 = x_1 + 1$:** Misclassifies the healthy point **$(0.8, 2.5)$** (which lies above the line, $2.5 > 1.8$) if predicting "ill" above the line, as well as the ill points $(3.5, 3.0)$, $(4, 4.2)$, and $(4.5, 2.8)$ which lie below it.

**(b)**
- **Task type:** **Classification** (predicting a discrete category: healthy vs. ill).
- **Learning paradigm:** **Supervised learning** (training points have ground-truth labels).
- **Features:** The two patient measurements, **$x_1$ and $x_2$**.
- **Label:** The patient's class/diagnosis (**healthy** $\circ$ vs. **ill** $\times$).

**(c)**
- **Parameters** (learned from data): **$w_1$** and **$b$** (along with $w_2$).
- **Hyperparameters** (set by the programmer): **learning rate $\eta$** and **number of training epochs**.
