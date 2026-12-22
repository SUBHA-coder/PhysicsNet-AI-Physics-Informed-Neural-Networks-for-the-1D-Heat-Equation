import os
import json

import numpy as np
import pandas as pd
import torch

from src.model import PINN
from src.physics import (
    analytical_solution,
    initial_condition,
    physics_residual
)


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODELS = {
    "Adam_Only": "models/pinn_heat_equation.pt",
    "Adam_LBFGS": "models/pinn_heat_lbfgs.pt"
}

RESULTS_DIR = "results"


def load_model(path):

    model = PINN().to(DEVICE)

    state = torch.load(
        path,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state)
    model.eval()

    return model


def calculate_metrics(predicted, exact):

    error = predicted - exact

    return {
        "mae": torch.mean(torch.abs(error)).item(),
        "rmse": torch.sqrt(
            torch.mean(error ** 2)
        ).item(),
        "relative_l2": (
            torch.linalg.vector_norm(error)
            / torch.linalg.vector_norm(exact)
        ).item(),
        "max_error": torch.max(
            torch.abs(error)
        ).item()
    }


def evaluate_model(model):

    # Denser evaluation grid
    x = torch.linspace(0, 1, 200, device=DEVICE)
    t = torch.linspace(0, 1, 200, device=DEVICE)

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

    metrics = calculate_metrics(predicted, exact)

    # ==========================================
    # INITIAL CONDITION ERROR
    # ==========================================

    x_initial = x.reshape(-1, 1)
    t_initial = torch.zeros_like(x_initial)

    with torch.no_grad():

        initial_pred = model(
            torch.cat(
                [x_initial, t_initial],
                dim=1
            )
        )

        initial_exact = initial_condition(x_initial)

        initial_mae = torch.mean(
            torch.abs(initial_pred - initial_exact)
        ).item()

    metrics["initial_condition_mae"] = initial_mae

    # ==========================================
    # BOUNDARY CONDITION ERROR
    # ==========================================

    t_boundary = t.reshape(-1, 1)

    x_left = torch.zeros_like(t_boundary)
    x_right = torch.ones_like(t_boundary)

    with torch.no_grad():

        left_pred = model(
            torch.cat(
                [x_left, t_boundary],
                dim=1
            )
        )

        right_pred = model(
            torch.cat(
                [x_right, t_boundary],
                dim=1
            )
        )

        boundary_mae = (
            torch.mean(torch.abs(left_pred))
            + torch.mean(torch.abs(right_pred))
        ).item() / 2

    metrics["boundary_condition_mae"] = boundary_mae

    # ==========================================
    # PHYSICS RESIDUAL
    # ==========================================

    residual_squared_sum = 0.0
    residual_count = 0

    batch_size = 250

    for start in range(0, len(x_flat), batch_size):

        residual = physics_residual(
            model,
            x_flat[start:start + batch_size],
            t_flat[start:start + batch_size]
        )

        residual_squared_sum += (
            residual.detach().square().sum().item()
        )

        residual_count += residual.numel()

    metrics["physics_residual_mse"] = (
        residual_squared_sum / residual_count
    )

    # ==========================================
    # TIME-WISE ERROR ANALYSIS
    # ==========================================

    time_results = []

    for time_value in [0.0, 0.25, 0.5, 0.75, 1.0]:

        x_time = x.reshape(-1, 1)

        t_time = torch.full_like(
            x_time,
            time_value
        )

        with torch.no_grad():

            pred_time = model(
                torch.cat(
                    [x_time, t_time],
                    dim=1
                )
            )

            exact_time = analytical_solution(
                x_time,
                t_time
            )

        time_metrics = calculate_metrics(
            pred_time,
            exact_time
        )

        time_results.append({
            "time": time_value,
            **time_metrics
        })

    return metrics, time_results


def main():

    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("\n========== FINAL RESEARCH EVALUATION ==========")

    all_metrics = []
    all_time_results = []

    for model_name, model_path in MODELS.items():

        print(f"\nEvaluating: {model_name}")

        model = load_model(model_path)

        metrics, time_results = evaluate_model(model)

        all_metrics.append({
            "model": model_name,
            **metrics
        })

        for result in time_results:

            all_time_results.append({
                "model": model_name,
                **result
            })

        for metric_name, value in metrics.items():

            print(f"{metric_name}: {value:.8f}")

    # ==========================================
    # SAVE RESULTS
    # ==========================================

    metrics_df = pd.DataFrame(all_metrics)

    time_df = pd.DataFrame(all_time_results)

    metrics_path = os.path.join(
        RESULTS_DIR,
        "final_research_metrics.csv"
    )

    time_path = os.path.join(
        RESULTS_DIR,
        "time_wise_errors.csv"
    )

    metrics_df.to_csv(
        metrics_path,
        index=False
    )

    time_df.to_csv(
        time_path,
        index=False
    )

    # ==========================================
    # IDENTIFY BEST MODEL
    # ==========================================

    best_index = metrics_df["relative_l2"].idxmin()

    best_model = metrics_df.loc[
        best_index,
        "model"
    ]

    print("\n========== FINAL COMPARISON ==========")

    print(
        metrics_df.to_string(
            index=False
        )
    )

    print("\nBest Model:", best_model)

    print("\nSaved:", metrics_path)
    print("Saved:", time_path)

    print("\n========== FINAL EVALUATION COMPLETED ==========")


if __name__ == "__main__":

    main()