# PhysicsNet AI: Mathematical and Experimental Research Notes

## 1. Research question and scope

**Question:** Can a Physics-Informed Neural Network (PINN) approximate the solution of a 1D heat equation using physical constraints, and does L-BFGS refinement improve a model initially trained with Adam?

**Scope:** Forward solution of a deterministic PDE on a fixed space-time domain, with known initial and boundary conditions. This is a controlled mathematical benchmark. The analytical solution is used to **evaluate** the model, not as labeled interior training data.

## 2. From conservation of energy to the heat equation

Consider a uniform rod with spatial coordinate `x` and time `t`. Let `u(x,t)` denote temperature, `k` thermal conductivity, `ρ` density, and `c_p` specific heat capacity. Fourier's law gives heat flux:

$$
q(x,t)=-k\frac{\partial u}{\partial x}.
$$

For a small segment of rod, energy conservation without internal sources gives:

$$
\rho c_p\frac{\partial u}{\partial t}=-\frac{\partial q}{\partial x}.
$$

Substituting Fourier's law, assuming constant material properties:

$$
\rho c_p\frac{\partial u}{\partial t}=k\frac{\partial^2u}{\partial x^2}.
$$

Define thermal diffusivity `α = k/(ρ c_p)`:

$$
\boxed{u_t=\alpha u_{xx}}.
$$

The project uses `α = 0.01` in a normalized domain, `x ∈ [0,1]` and `t ∈ [0,1]`. Since physical units were not specified, temperature values and errors are best interpreted in the chosen normalized units.

### Physical meaning of the derivatives

- `u_t`: how quickly temperature changes at a fixed position.
- `u_x`: spatial temperature gradient; determines direction of heat flux.
- `u_xx`: curvature of the temperature profile; drives local temperature change.
- `α`: diffusivity, controlling the rate of smoothing of temperature differences.

At a local peak, `u_xx < 0`, so `u_t < 0`: the peak cools. At a local valley, `u_xx > 0`, so temperature rises.

## 3. Initial and boundary value problem

We solve:

$$
\begin{aligned}
u_t-0.01u_{xx}&=0 && 0<x<1,\;0<t\le1,\\
u(x,0)&=\sin(\pi x) && 0\le x\le1,\\
u(0,t)&=0,\qquad u(1,t)=0 && 0\le t\le1.
\end{aligned}
$$

The two endpoint conditions are **homogeneous Dirichlet boundary conditions**. The sine initial profile is zero at both endpoints and peaks at the rod's midpoint.

### Deriving the analytical solution by separation of variables

Assume `u(x,t) = X(x)T(t)`. Substitute into the PDE:

$$
X(x)T'(t)=\alpha X''(x)T(t).
$$

Divide by `αXT` where nonzero:

$$
\frac{T'}{\alpha T}=\frac{X''}{X}=-\lambda.
$$

Thus:

$$
X''+\lambda X=0,\qquad T'+\alpha\lambda T=0.
$$

With `X(0)=X(1)=0`, nontrivial eigenfunctions are:

$$
X_n(x)=\sin(n\pi x),\qquad \lambda_n=(n\pi)^2,\quad n=1,2,\ldots
$$

The time factor is:

$$
T_n(t)=e^{-\alpha(n\pi)^2t}.
$$

The general Fourier-sine solution is:

$$
u(x,t)=\sum_{n=1}^{\infty}b_ne^{-\alpha(n\pi)^2t}\sin(n\pi x).
$$

Since the initial condition is exactly `sin(πx)`, only `b_1 = 1` is nonzero:

$$
\boxed{u_{\mathrm{exact}}(x,t)=e^{-0.01\pi^2t}\sin(\pi x)}.
$$

### Direct verification

Differentiate:

$$
u_t=-\alpha\pi^2e^{-\alpha\pi^2t}\sin(\pi x),
$$

$$
u_x=\pi e^{-\alpha\pi^2t}\cos(\pi x),
$$

$$
u_{xx}=-\pi^2e^{-\alpha\pi^2t}\sin(\pi x).
$$

Therefore:

$$
u_t-\alpha u_{xx}=0.
$$

At `t=0`, the solution equals `sin(πx)`; at `x=0` and `x=1`, it is zero. Hence the exact expression satisfies the PDE and all prescribed conditions.

For a concrete check, at `x=0.5` and `t=0.5`:

$$
u(0.5,0.5)=e^{-0.005\pi^2}\approx0.95185.
$$

## 4. PINN approximation

The network represents a parameterized smooth function:

$$
u_\theta(x,t)=\mathrm{MLP}_\theta([x,t]).
$$

Architecture:

- Input dimension 2: `(x,t)`
- Four hidden fully connected layers, 64 units each
- Tanh nonlinearities
- Scalar output: estimated temperature
- Xavier-normal weight initialization and zero biases

Layer equations:

$$
h_0=[x,t]^\top,\qquad h_\ell=\tanh(W_\ell h_{\ell-1}+b_\ell),\quad\ell=1,\ldots,4,
$$

$$
u_\theta=W_5h_4+b_5.
$$

Parameter count:

$$
\underbrace{(2\cdot64+64)}_{192}+\underbrace{3(64\cdot64+64)}_{12480}+\underbrace{(64\cdot1+1)}_{65}=\boxed{12737}.
$$

Tanh is smooth and has well-defined higher derivatives. In contrast, a ReLU MLP has zero second derivatives almost everywhere away from its kinks, making a straightforward second-derivative PDE residual less suitable.

## 5. Automatic differentiation and the physics residual

Define the residual:

$$
r_\theta(x,t)=\frac{\partial u_\theta}{\partial t}-\alpha\frac{\partial^2u_\theta}{\partial x^2}.
$$

PyTorch computes `u_t` and `u_x` by differentiating the model output with respect to input tensors. It then differentiates `u_x` again with respect to `x` to obtain `u_xx`. `create_graph=True` is essential because the resulting derivative calculations must themselves remain differentiable with respect to the network parameters during backpropagation.

Conceptual implementation:

```python
u = model(torch.cat([x, t], dim=1))
u_t = torch.autograd.grad(u, t, torch.ones_like(u), create_graph=True)[0]
u_x = torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True)[0]
u_xx = torch.autograd.grad(u_x, x, torch.ones_like(u_x), create_graph=True)[0]
residual = u_t - 0.01 * u_xx
```

Inputs must require gradients for these derivatives. This is **automatic differentiation**, not finite differencing and not symbolic differentiation. No interior temperature labels are required to compute the residual.

## 6. Loss function: how physics enters training

Let `N_f` be the number of interior collocation points, `N_i` the number of initial points, and `N_b` the number of sampled times at each endpoint.

**PDE residual loss:**

$$
\mathcal L_f=\frac1{N_f}\sum_{j=1}^{N_f}\left[u_{\theta,t}(x_j,t_j)-\alpha u_{\theta,xx}(x_j,t_j)\right]^2.
$$

**Initial condition loss:**

$$
\mathcal L_i=\frac1{N_i}\sum_{j=1}^{N_i}\left[u_\theta(x_j,0)-\sin(\pi x_j)\right]^2.
$$

**Boundary loss:**

$$
\mathcal L_b=\frac1{N_b}\sum_{j=1}^{N_b}u_\theta(0,t_j)^2+\frac1{N_b}\sum_{j=1}^{N_b}u_\theta(1,t_j)^2.
$$

**Total loss:**

$$
\boxed{\mathcal L(\theta)=w_f\mathcal L_f+w_i\mathcal L_i+w_b\mathcal L_b},\qquad w_f=w_i=w_b=1.
$$

The model uses **soft constraints**: initial/boundary conditions are encouraged through penalties, not imposed exactly by construction. A tiny physics residual alone is insufficient: a constant function has zero `u_t` and `u_xx` but generally violates the specified initial profile.

The implemented boundary loss sums two endpoint MSEs rather than averaging them; the reported boundary-condition MAE during final evaluation averages the two endpoint absolute errors. These are distinct quantities.

## 7. Training and optimization

### 7.1 Sampling

The Adam training script samples:

- `N_f = 1000` random collocation points in the space-time domain
- `N_i = 200` random positions at `t=0`
- `N_b = 200` random time points, used at both `x=0` and `x=1`

The points are sampled once at the beginning of the training run and reused each epoch. Seed 42 is used for the training script. No interior exact-solution labels are used in the loss.

### 7.2 Adam stage

Adam uses a first-moment estimate `m_k` and a second-moment estimate `v_k` of gradients `g_k = ∇_θ L(θ_k)`:

$$
m_k=\beta_1m_{k-1}+(1-\beta_1)g_k,
$$

$$
v_k=\beta_2v_{k-1}+(1-\beta_2)g_k^2.
$$

After bias correction:

$$
\theta_{k+1}=\theta_k-\eta\frac{\hat m_k}{\sqrt{\hat v_k}+\epsilon}.
$$

The run used `η = 0.001`, **3,000 epochs**, and saved `models/pinn_heat_equation.pt`.

### 7.3 L-BFGS refinement

L-BFGS is a limited-memory quasi-Newton method. It approximates inverse-Hessian information from recent changes in parameters and gradients:

$$
s_k=\theta_{k+1}-\theta_k,\qquad y_k=g_{k+1}-g_k.
$$

Its search direction is conceptually:

$$
p_k=-H_kg_k,
$$

where `H_k` is an approximation to the inverse Hessian. A line search selects a step along this direction. The project uses PyTorch `LBFGS(lr=1.0, max_iter=20, history_size=50, line_search_fn='strong_wolfe')` with up to 100 outer `optimizer.step(closure)` calls.

The closure recomputes the loss and gradients as required by L-BFGS. A single outer call can perform several internal function evaluations; **100 outer steps are not equivalent to 100 Adam updates**.

The refinement loads the existing Adam checkpoint and saves `models/pinn_heat_lbfgs.pt`. This compares **Adam-only vs. Adam followed by L-BFGS**, not independent Adam-from-scratch vs. L-BFGS-from-scratch runs.

**Recorded refinement:** 3.39 s on CPU, reported loss approximately `7.33 × 10⁻⁶` by step 10 and unchanged at displayed precision afterward. The time excludes the initial Adam stage and is not a hardware-independent benchmark.

## 8. Evaluation metrics

For `N` evaluation points, let `e_j = u_θ(x_j,t_j) - u_exact(x_j,t_j)`.

**Mean absolute error:**

$$
\mathrm{MAE}=\frac1N\sum_{j=1}^N|e_j|.
$$

**Root mean squared error:**

$$
\mathrm{RMSE}=\sqrt{\frac1N\sum_{j=1}^Ne_j^2}.
$$

**Relative L2 error:**

$$
E_{L2}=\frac{\sqrt{\sum_j e_j^2}}{\sqrt{\sum_j u_{\mathrm{exact},j}^2}}.
$$

Multiply by 100 to express this ratio as a percentage. It is a **norm ratio**, not the percentage of grid points predicted correctly.

**Maximum absolute error:**

$$
E_{\max}=\max_j|e_j|.
$$

**Physics residual MSE:**

$$
\mathrm{MSE}_r=\frac1N\sum_jr_\theta(x_j,t_j)^2.
$$

**Initial-condition MAE:** average `|u_θ(x,0) − sin(πx)|` across sampled positions.

**Boundary-condition MAE:** the mean of the endpoint MAEs at `x=0` and `x=1`.

These metrics measure different failure modes. Small solution error does not guarantee a small PDE residual, and a small residual does not guarantee satisfaction of initial/boundary data.

## 9. Observed results

### 9.1 Initial evaluation: 100 × 100 grid

| Metric               |    Adam only | Adam + L-BFGS |
| -------------------- | -----------: | ------------: |
| MAE                  |   0.00161435 |    0.00058431 |
| RMSE                 |   0.00208648 |    0.00070257 |
| Relative L2          |   0.00311303 |    0.00104824 |
| Max absolute error   |   0.00651574 |    0.00257937 |
| Physics residual MSE | 0.0000162610 |  0.0000057699 |

### 9.2 Final evaluation: 200 × 200 grid (40,000 points)

| Metric                 |  Adam only |        Adam + L-BFGS |
| ---------------------- | ---------: | -------------------: |
| MAE                    | 0.00160860 | **0.00058391** |
| RMSE                   | 0.00208049 | **0.00070080** |
| Relative L2            | 0.00309631 | **0.00104297** |
| Max absolute error     | 0.00651550 | **0.00258049** |
| Initial-condition MAE  | 0.00341030 | **0.00070876** |
| Boundary-condition MAE | 0.00182783 | **0.00056756** |
| Physics residual MSE   | 0.00001533 | **0.00000560** |

The final relative L2 error of `0.00104297` equals **0.1043%**. The Adam-only error of `0.00309631` equals **0.3096%**.

Relative reduction in relative L2 error:

$$
\frac{0.00309631-0.00104297}{0.00309631}\times100\%\approx\boxed{66.32\%}.
$$

Approximate reductions using the displayed rounded values:

- MAE: **63.7%**
- RMSE: **66.3%**
- Initial-condition MAE: **79.2%**
- Boundary-condition MAE: **68.9%**
- Physics residual MSE: **63.5%** (using rounded final-grid values)

The 100 × 100 and 200 × 200 evaluations are different discretizations of the **same** domain, not tests on different physical systems.

### 9.3 Time-wise analysis

The final evaluation script also measures MAE, RMSE, relative L2 and maximum error at `t = 0, 0.25, 0.5, 0.75, 1.0`, saved to `results/time_wise_errors.csv`. No numerical time-wise values were supplied in the terminal output, so no time-specific performance claims are made here.

## 10. Scientific interpretation

**Main observation:** For this benchmark and these saved checkpoints, refining the Adam solution with L-BFGS reduced all measured final-grid errors and PDE residual MSE.

**Why this can happen:** Adam is effective for broad initial progress on a nonlinear loss landscape, while quasi-Newton curvature estimates can support fine optimization near a useful solution. This is an explanation of the method, **not proof** of the specific mechanism in this run.

**Why the result is meaningful:** The exact solution is analytically verified, so numerical errors can be directly quantified. Both candidate networks have the same architecture and are evaluated on the same grid.

**What is not established:** General superiority of L-BFGS across random seeds, PDEs, training budgets, hardware, or out-of-domain conditions.

## 11. Reproducibility and limitations

- Only one reported training configuration and run; no confidence intervals or seed-to-seed variance.
- Training uses fixed randomly sampled collocation points; accuracy between points depends on learned smoothness and generalization.
- Loss weights are all 1; alternative balancing strategies were not evaluated.
- The exact solution and zero Dirichlet boundaries make this a relatively simple benchmark.
- The 200 × 200 grid is denser but covers the same domain, so it is not independent physical validation.
- Adam training time and total compute cost were not reported; the 3.39 s measurement is for L-BFGS refinement only.
- Comparisons are **sequential optimization** rather than matched-compute, independent optimizer trials.
- The outputs represent a normalized mathematical temperature field; no experimental sensor measurements were used.
- The reported physics residual is evaluated numerically at discrete grid points, not proven zero everywhere.

## 12. Next research directions

1. **Seed robustness:** run 5–10 seeds, report mean, standard deviation, and worst-case errors.
2. **Sampling study:** compare uniform random, Latin hypercube, and adaptive residual-based collocation.
3. **Loss balancing:** sweep `w_f`, `w_i`, `w_b`; consider adaptive weighting.
4. **Architecture ablation:** compare 2/4/6 layers, 32/64/128 units, Tanh versus sinusoidal activations.
5. **Optimizer fairness:** compare Adam, L-BFGS, and hybrid training at matched wall-clock budgets.
6. **Physical generalization:** vary diffusivity, initial profiles, boundary conditions, and time horizons.
7. **Hard constraints:** use a trial solution such as `u_θ(x,t)=sin(πx)+t·x(1−x)·N_θ(x,t)` to satisfy the initial and endpoint conditions exactly for this setup; compare against soft penalties.
8. **Inverse problem:** learn unknown `α` from sparse temperature observations while enforcing the PDE.
9. **Higher dimensions:** extend to 2D heat diffusion and study scaling of second-order derivatives.

## 13. Implementation map

| Research element                         | Code                                  |
| ---------------------------------------- | ------------------------------------- |
| Exact solution, PDE residual, conditions | `src/physics.py`                    |
| MLP architecture                         | `src/model.py`                      |
| Physics, initial, boundary losses        | `src/losses.py`                     |
| Adam training                            | `src/train.py`                      |
| Initial numerical evaluation             | `experiments/evaluate.py`           |
| Plots                                    | `experiments/visualize.py`          |
| L-BFGS refinement                        | `experiments/lbfgs_optimization.py` |
| MLflow tracking                          | `experiments/mlflow_tracking.py`    |
| Final 40,000-point evaluation            | `experiments/final_evaluation.py`   |

## 14. Conclusion

PhysicsNet AI demonstrates how **calculus, differential equations, deep learning, and numerical optimization** can be combined to solve a scientific benchmark without interior solution labels. The network learned a temperature field consistent with the heat equation and its prescribed conditions. On the 200 × 200 grid, Adam + L-BFGS achieved **0.1043% relative L2 error**, versus **0.3096%** for Adam only, a **66.32% relative reduction**. The strongest supported conclusion is that **L-BFGS refinement improved this specific trained PINN**. General conclusions require additional equations, seeds, and controlled experiments.

---

**Evidence provenance:** All numerical model results in this document are transcribed from the user's PhysicsNet AI terminal outputs for evaluation, optimizer refinement, MLflow tracking, and final evaluation. Equations are derived for the stated mathematical setup. No unreported experiments or measurements are assumed.
