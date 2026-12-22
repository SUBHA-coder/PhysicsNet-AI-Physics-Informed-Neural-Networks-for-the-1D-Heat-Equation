import os
import json

import torch
import mlflow
import pandas as pd

from src.model import PINN
from src.physics import analytical_solution, physics_residual


# ==========================================
# CONFIGURATION
# ==========================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

EXPERIMENT_NAME = "PhysicsNet_AI_PINN_Optimization"

MODELS = {
    "Adam_Only": "models/pinn_heat_equation.pt",
    "Adam_LBFGS": "models/pinn_heat_lbfgs.pt"
}

RESULTS_DIR = "results"


# ==========================================
# LOAD MODEL
# ==========================================

def load_model(path):

    model = PINN().to(DEVICE)

    state_dict = torch.load(
        path,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state_dict)

    model.eval()

    return model


# ==========================================
# EVALUATE MODEL
# ==========================================

def evaluate_model(model):

    x = torch.linspace(0, 1, 100, device=DEVICE)
    t = torch.linspace(0, 1, 100, device=DEVICE)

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

        exact = analytical_solution(x_flat, t_flat)

        errors = predicted - exact

        mae = torch.mean(torch.abs(errors)).item()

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

    # Calculate physics residual in batches
    residual_squares = []

    batch_size = 250

    for start in range(0, len(x_flat), batch_size):

        residual = physics_residual(
            model,
            x_flat[start:start + batch_size],
            t_flat[start:start + batch_size]
        )

        residual_squares.append(
            residual.detach().square().cpu()
        )

    physics_mse = torch.cat(
        residual_squares
    ).mean().item()

    return {
        "mae": mae,
        "rmse": rmse,
        "relative_l2": relative_l2,
        "max_absolute_error": max_error,
        "physics_residual_mse": physics_mse
    }


# ==========================================
# TRACK EXPERIMENTS
# ==========================================

def track_experiments():

    os.makedirs(RESULTS_DIR, exist_ok=True)

    mlflow.set_tracking_uri(
        "sqlite:///mlflow.db"
    )

    mlflow.set_experiment(EXPERIMENT_NAME)

    comparison = []

    print("\n========== MLFLOW EXPERIMENT TRACKING ==========")

    for model_name, model_path in MODELS.items():

        print(f"\nEvaluating: {model_name}")

        model = load_model(model_path)

        metrics = evaluate_model(model)

        with mlflow.start_run(run_name=model_name):

            # Log parameters
            mlflow.log_params({
                "architecture": "MLP",
                "hidden_layers": 4,
                "hidden_neurons": 64,
                "activation": "Tanh",
                "physics_equation": "1D_Heat_Equation",
                "thermal_diffusivity": 0.01,
                "optimizer": model_name,
                "training_physics_points": 1000,
                "training_initial_points": 200,
                "training_boundary_points": 200
            })

            # Log metrics
            mlflow.log_metrics(metrics)

            # Log model checkpoint
            mlflow.log_artifact(
                model_path,
                artifact_path="model_checkpoint"
            )

            # Log training history
            if model_name == "Adam_Only":

                history_path = os.path.join(
                    RESULTS_DIR,
                    "training_history.csv"
                )

            else:

                history_path = os.path.join(
                    RESULTS_DIR,
                    "lbfgs_history.csv"
                )

            if os.path.exists(history_path):

                mlflow.log_artifact(
                    history_path,
                    artifact_path="training_history"
                )

            print("Metrics:", metrics)

        comparison.append({
            "model": model_name,
            **metrics
        })

    # ==========================================
    # SAVE COMPARISON
    # ==========================================

    comparison_df = pd.DataFrame(comparison)

    comparison_path = os.path.join(
        RESULTS_DIR,
        "mlflow_model_comparison.csv"
    )

    comparison_df.to_csv(
        comparison_path,
        index=False
    )

    print("\n========== FINAL MODEL COMPARISON ==========")

    print(comparison_df.to_string(index=False))

    print("\nComparison saved:", comparison_path)

    print("\n========== MLFLOW TRACKING COMPLETED ==========")


if __name__ == "__main__":

    track_experiments()