# PhysicsNet AI

**Physics-Informed Neural Networks for the 1D Heat Equation**

A reproducible scientific machine-learning project that solves a partial differential equation (PDE) with a neural network trained on **physical constraints rather than labeled interior temperatures**. It compares an Adam-trained PINN with the same network refined using L-BFGS, validates both against an exact solution, and logs experiments in MLflow.

## Highlights

- **Best model:** Adam + L-BFGS refinement
- **Relative L2 error:** **0.00104297 (0.1043%)** on a 200 × 200 evaluation grid
- **Improvement over Adam only:** **66.32% lower relative L2 error**
- **Physics residual MSE:** **0.00000560** (rounded)
- **Model:** fully connected PyTorch network, 4 hidden layers × 64 Tanh units, **12,737 parameters**
- **Benchmark:** 1D heat equation with an analytical reference solution

> These are measured results from one configuration and training run, not a general claim that L-BFGS always outperforms Adam. The exact solution is used for evaluation, not for interior supervised training.

## The problem

We model temperature `u(x,t)` along a unit-length rod for `0 ≤ x ≤ 1`, `0 ≤ t ≤ 1`:

$$
\frac{\partial u}{\partial t}=\alpha\frac{\partial^2u}{\partial x^2},\qquad \alpha=0.01.
$$

Initial and boundary conditions:

$$
u(x,0)=\sin(\pi x),\qquad u(0,t)=u(1,t)=0.
$$

The known exact solution provides a reliable benchmark:

$$
u_{\mathrm{exact}}(x,t)=e^{-\alpha\pi^2t}\sin(\pi x).
$$

A neural network maps `(x, t) → predicted temperature`. Its training loss penalizes violations of the PDE, the initial profile, and the two fixed-temperature boundaries:

$$
\mathcal L=\mathcal L_{\mathrm{physics}}+\mathcal L_{\mathrm{initial}}+\mathcal L_{\mathrm{boundary}}.
$$

For derivations of every equation, autograd details, optimization, and error metrics, see **[RESEARCH.md](RESEARCH.md)**.

## Architecture and workflow

1. Sample interior collocation points `(x,t)` and points on the initial and boundary surfaces.
2. Evaluate the Tanh MLP at these points.
3. Use PyTorch autograd to obtain `u_t` and `u_xx`.
4. Minimize physics, initial-condition, and boundary-condition MSE using Adam.
5. Load the Adam checkpoint and refine it with L-BFGS.
6. Compare both checkpoints against the exact solution, visualize errors, and log metrics/artifacts in MLflow.

**Model architecture:** `2 → 64 → 64 → 64 → 64 → 1`, Tanh after each hidden linear layer, Xavier-normal weight initialization, zero biases.

## Results

Final evaluation on a **200 × 200 (40,000-point)** grid:

| Metric                 |  Adam only |        Adam + L-BFGS |
| ---------------------- | ---------: | -------------------: |
| MAE                    | 0.00160860 | **0.00058391** |
| RMSE                   | 0.00208049 | **0.00070080** |
| Relative L2 error      | 0.00309631 | **0.00104297** |
| Maximum absolute error | 0.00651550 | **0.00258049** |
| Initial-condition MAE  | 0.00341030 | **0.00070876** |
| Boundary-condition MAE | 0.00182783 | **0.00056756** |
| Physics residual MSE   | 0.00001533 | **0.00000560** |

The earlier 100 × 100 grid evaluation reported relative L2 errors of `0.00311303` (Adam) and `0.00104824` (Adam + L-BFGS). The small differences arise from grid resolution.

L-BFGS refinement in the recorded run took **3.39 seconds on CPU**, with the reported loss reaching approximately `0.00000733`. This time excludes initial Adam training.

## Tech stack

Python 3.12, PyTorch, NumPy, SciPy, pandas, Matplotlib, scikit-learn, MLflow. The training and evaluation scripts use PyTorch autograd; the LLM API is not required.

## Repository structure

```text
PhysicsNet AI/
├── src/
│   ├── physics.py                 # PDE, conditions, exact solution, residual
│   ├── model.py                   # PINN MLP
│   ├── losses.py                  # Three losses and weighted total
│   └── train.py                   # Adam training and checkpoint
├── tests/
│   ├── test_physics.py
│   └── test_losses.py
├── experiments/
│   ├── evaluate.py                # 100 × 100 evaluation
│   ├── visualize.py               # Temperature and error plots
│   ├── lbfgs_optimization.py      # Refinement from Adam checkpoint
│   ├── mlflow_tracking.py         # Log both saved checkpoints
│   └── final_evaluation.py        # 200 × 200 grid and condition errors
├── models/                        # Generated .pt checkpoints
├── results/                       # Generated CSV, JSON, PNG outputs
├── notebooks/                     # Optional exploration
├── configs/                       # Optional configuration
├── README.md
└── RESEARCH.md
```

## Setup (Windows PowerShell)

Run from the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch numpy scipy pandas matplotlib scikit-learn mlflow tqdm
```

If your environment already exists, just activate it. The code is CPU-compatible; CUDA is used automatically when available.

## Reproduce the experiments

Run in order from the repository root:

```powershell
python -m tests.test_physics
python -m tests.test_losses
python -m src.model
python -m src.train
python -m experiments.evaluate
python -m experiments.visualize
python -m experiments.lbfgs_optimization
python -m experiments.mlflow_tracking
python -m experiments.final_evaluation
```

**Important:** `experiments.lbfgs_optimization` requires `models/pinn_heat_equation.pt`, and the MLflow and final-evaluation scripts require both model checkpoints. CPU training can take time because computing second derivatives requires higher-order automatic differentiation.

View the tracking UI:

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open `http://127.0.0.1:5000` and select `PhysicsNet_AI_PINN_Optimization`.

## Outputs

- `models/pinn_heat_equation.pt`: Adam checkpoint
- `models/pinn_heat_lbfgs.pt`: Adam + L-BFGS checkpoint
- `results/training_history.csv`, `results/lbfgs_history.csv`: optimizer histories
- `results/evaluation_metrics.json`, `results/evaluation_predictions.csv`: baseline validation
- `results/exact_temperature.png`, `pinn_temperature.png`, `absolute_error.png`, `temperature_comparison.png`: visualization artifacts inside `results/`
- `results/optimizer_comparison.json`, `results/mlflow_model_comparison.csv`: optimizer comparison
- `results/final_research_metrics.csv`, `results/time_wise_errors.csv`: final numerical evaluation
- `mlflow.db`: local tracking database

## Interpretation and limitations

The hybrid optimizer performed better on **this** heat-equation test across all reported metrics. A low PDE residual alone does not prove an accurate solution; the initial/boundary errors and comparison to the exact solution matter. Both models were assessed on the same domain used to formulate the physics problem. This is a benchmark, not validation on real sensor data or a new physical regime. The Adam-only versus Adam+L-BFGS comparison measures the **incremental benefit of refinement**, not a controlled from-scratch optimizer contest.

## Future experiments

- Repeat across multiple seeds and report mean ± standard deviation.
- Test different diffusivities, longer time horizons, and boundary conditions.
- Study collocation sampling, loss weighting, and network depth/width.
- Compare optimizers at matched compute budgets.
- Extend to 2D heat diffusion or inverse problems where diffusivity is unknown.

## Research documentation

See **[RESEARCH.md](RESEARCH.md)** for the complete mathematical derivation, training objective, automatic differentiation, evaluation formulas, experimental evidence, limitations, and further-study directions.
