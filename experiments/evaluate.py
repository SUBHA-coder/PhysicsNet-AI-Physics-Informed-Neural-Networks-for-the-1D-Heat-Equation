import os
import json

import numpy as np
import torch

from src.model import PINN
from src.physics import (
    analytical_solution,
    physics_residual
)


# ==========================================
# CONFIGURATION
# ==========================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODEL_PATH = "models/pinn_heat_equation.pt"

RESULTS_DIR = "results"


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

def load_model():

    model = PINN().to(DEVICE)

    state_dict = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state_dict)

    model.eval()

    return model


# ==========================================
# GENERATE EVALUATION GRID
# ==========================================

def generate_test_data():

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

    return x_flat, t_flat


# ==========================================
# EVALUATION FUNCTION
# ==========================================

def evaluate():

    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("\n========== PHYSICSNET AI EVALUATION ==========")

    model = load_model()

    x, t = generate_test_data()

    inputs = torch.cat(
        [x, t],
        dim=1
    )

    # Neural network predictions
    with torch.no_grad():

        predictions = model(inputs)

        exact = analytical_solution(x, t)

    # ==========================================
    # ERROR METRICS
    # ==========================================

    errors = predictions - exact

    mae = torch.mean(
        torch.abs(errors)
    ).item()

    rmse = torch.sqrt(
        torch.mean(errors ** 2)
    ).item()

    relative_l2 = (
        torch.linalg.vector_norm(errors)
        / torch.linalg.vector_norm(exact)
    ).item()

    max_error = torch.max(
        torch.abs(errors)
    ).item()

    # ==========================================
    # PHYSICS RESIDUAL
    # ==========================================

    # Evaluate residual in batches to limit memory usage
    residual_values = []

    batch_size = 250

    for start in range(0, len(x), batch_size):

        x_batch = x[start:start + batch_size]
        t_batch = t[start:start + batch_size]

        residual = physics_residual(
            model,
            x_batch,
            t_batch
        )

        residual_values.append(
            residual.detach().cpu()
        )

    residuals = torch.cat(residual_values)

    physics_mse = torch.mean(
        residuals ** 2
    ).item()

    # ==========================================
    # PRINT RESULTS
    # ==========================================

    print(f"MAE: {mae:.8f}")
    print(f"RMSE: {rmse:.8f}")
    print(f"Relative L2 Error: {relative_l2:.8f}")
    print(f"Maximum Absolute Error: {max_error:.8f}")
    print(f"Physics Residual MSE: {physics_mse:.10f}")

    # ==========================================
    # SAVE METRICS
    # ==========================================

    metrics = {
        "MAE": mae,
        "RMSE": rmse,
        "Relative_L2_Error": relative_l2,
        "Maximum_Absolute_Error": max_error,
        "Physics_Residual_MSE": physics_mse
    }

    metrics_path = os.path.join(
        RESULTS_DIR,
        "evaluation_metrics.json"
    )

    with open(metrics_path, "w") as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    print("\nMetrics saved to:", metrics_path)

    # ==========================================
    # SAVE PREDICTIONS
    # ==========================================

    import pandas as pd

    results_df = pd.DataFrame({
        "x": x.detach().cpu().numpy().flatten(),
        "t": t.detach().cpu().numpy().flatten(),
        "predicted": predictions.detach().cpu().numpy().flatten(),
        "exact": exact.detach().cpu().numpy().flatten(),
        "absolute_error": torch.abs(errors).detach().cpu().numpy().flatten()
    })

    predictions_path = os.path.join(
        RESULTS_DIR,
        "evaluation_predictions.csv"
    )

    results_df.to_csv(
        predictions_path,
        index=False
    )

    print("Predictions saved to:", predictions_path)

    print("\n========== EVALUATION COMPLETED ==========")

    return metrics


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    evaluate()