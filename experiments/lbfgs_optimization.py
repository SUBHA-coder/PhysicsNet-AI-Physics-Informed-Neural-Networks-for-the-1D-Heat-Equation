import os
import json
import time

import torch
import pandas as pd

from src.model import PINN
from src.losses import total_loss
from src.physics import analytical_solution


# ==========================================
# CONFIGURATION
# ==========================================

SEED = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

ADAM_MODEL_PATH = "models/pinn_heat_equation.pt"

LBFGS_MODEL_PATH = "models/pinn_heat_lbfgs.pt"

RESULTS_DIR = "results"

N_PHYSICS = 1000
N_INITIAL = 200
N_BOUNDARY = 200

LBFGS_STEPS = 100


# ==========================================
# LOAD ADAM-TRAINED MODEL
# ==========================================

def load_adam_model():

    model = PINN().to(DEVICE)

    state_dict = torch.load(
        ADAM_MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state_dict)

    return model


# ==========================================
# GENERATE COLLOCATION POINTS
# ==========================================

def generate_points():

    torch.manual_seed(SEED)

    x_f = torch.rand(
        N_PHYSICS, 1, device=DEVICE
    )

    t_f = torch.rand(
        N_PHYSICS, 1, device=DEVICE
    )

    x_i = torch.rand(
        N_INITIAL, 1, device=DEVICE
    )

    t_b = torch.rand(
        N_BOUNDARY, 1, device=DEVICE
    )

    return x_f, t_f, x_i, t_b


# ==========================================
# EVALUATE RELATIVE L2 ERROR
# ==========================================

def evaluate_relative_l2(model):

    model.eval()

    x = torch.linspace(
        0, 1, 100, device=DEVICE
    )

    t = torch.linspace(
        0, 1, 100, device=DEVICE
    )

    X, T = torch.meshgrid(
        x, t, indexing="ij"
    )

    x_flat = X.reshape(-1, 1)
    t_flat = T.reshape(-1, 1)

    inputs = torch.cat(
        [x_flat, t_flat],
        dim=1
    )

    with torch.no_grad():

        predicted = model(inputs)

        exact = analytical_solution(
            x_flat,
            t_flat
        )

        relative_l2 = (
            torch.linalg.vector_norm(predicted - exact)
            / torch.linalg.vector_norm(exact)
        ).item()

    return relative_l2


# ==========================================
# L-BFGS OPTIMIZATION
# ==========================================

def optimize():

    os.makedirs("models", exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("\n========== L-BFGS OPTIMIZATION ==========")

    print("Device:", DEVICE)

    model = load_adam_model()

    adam_error = evaluate_relative_l2(model)

    print(f"\nAdam Relative L2 Error: {adam_error:.8f}")

    x_f, t_f, x_i, t_b = generate_points()

    optimizer = torch.optim.LBFGS(
        model.parameters(),
        lr=1.0,
        max_iter=20,
        history_size=50,
        line_search_fn="strong_wolfe"
    )

    history = []

    start_time = time.time()

    for step in range(1, LBFGS_STEPS + 1):

        model.train()

        def closure():

            optimizer.zero_grad()

            loss, _ = total_loss(
                model,
                x_f,
                t_f,
                x_i,
                t_b
            )

            if not torch.isfinite(loss).item():
                raise RuntimeError(
                    "Non-finite loss during L-BFGS"
                )

            loss.backward()

            return loss

        optimizer.step(closure)

        # Record loss after the optimizer update
        loss, components = total_loss(
            model,
            x_f,
            t_f,
            x_i,
            t_b
        )

        history.append({
            "step": step,
            "total_loss": loss.item(),
            "physics_loss": components["physics_loss"],
            "initial_loss": components["initial_loss"],
            "boundary_loss": components["boundary_loss"]
        })

        if step == 1 or step % 10 == 0:

            print(
                f"Step [{step}/{LBFGS_STEPS}] "
                f"Total Loss: {loss.item():.8f}"
            )

    elapsed = time.time() - start_time

    # ==========================================
    # FINAL EVALUATION
    # ==========================================

    lbfgs_error = evaluate_relative_l2(model)

    improvement = (
        (adam_error - lbfgs_error)
        / adam_error
    ) * 100 if adam_error > 0 else 0.0

    print("\n========== OPTIMIZER COMPARISON ==========")

    print(f"Adam Relative L2: {adam_error:.8f}")

    print(f"Adam + L-BFGS Relative L2: {lbfgs_error:.8f}")

    print(f"Relative Error Reduction: {improvement:.2f}%")

    print(f"Optimization Time: {elapsed:.2f} seconds")

    # ==========================================
    # SAVE MODEL
    # ==========================================

    torch.save(
        model.state_dict(),
        LBFGS_MODEL_PATH
    )

    # ==========================================
    # SAVE HISTORY
    # ==========================================

    pd.DataFrame(history).to_csv(
        os.path.join(
            RESULTS_DIR,
            "lbfgs_history.csv"
        ),
        index=False
    )

    # ==========================================
    # SAVE COMPARISON
    # ==========================================

    comparison = {
        "adam_relative_l2": adam_error,
        "adam_lbfgs_relative_l2": lbfgs_error,
        "relative_error_reduction_percent": improvement,
        "optimization_time_seconds": elapsed
    }

    with open(
        os.path.join(
            RESULTS_DIR,
            "optimizer_comparison.json"
        ),
        "w"
    ) as file:

        json.dump(
            comparison,
            file,
            indent=4
        )

    print("\nModel saved:", LBFGS_MODEL_PATH)

    print("Comparison saved successfully!")

    print("\n========== OPTIMIZATION COMPLETED ==========")


if __name__ == "__main__":

    optimize()