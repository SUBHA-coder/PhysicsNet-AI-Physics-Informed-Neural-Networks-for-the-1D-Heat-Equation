import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


RESULTS_DIR = "results"

os.makedirs(RESULTS_DIR, exist_ok=True)


def visualize():

    print("\n========== PHYSICSNET AI VISUALIZATION ==========")

    # Load evaluation predictions
    df = pd.read_csv(
        os.path.join(
            RESULTS_DIR,
            "evaluation_predictions.csv"
        )
    )

    # Get grid dimensions
    x_values = np.sort(df["x"].unique())
    t_values = np.sort(df["t"].unique())

    nx = len(x_values)
    nt = len(t_values)

    # Reshape evaluation results
    exact = df["exact"].to_numpy().reshape(nx, nt)
    predicted = df["predicted"].to_numpy().reshape(nx, nt)
    error = df["absolute_error"].to_numpy().reshape(nx, nt)

    extent = [
        t_values.min(),
        t_values.max(),
        x_values.min(),
        x_values.max()
    ]

    # ==========================================
    # 1. EXACT TEMPERATURE HEATMAP
    # ==========================================

    plt.figure(figsize=(9, 6))

    plt.imshow(
        exact,
        extent=extent,
        origin="lower",
        aspect="auto",
        cmap="inferno"
    )

    plt.colorbar(label="Temperature")

    plt.xlabel("Time")
    plt.ylabel("Position")

    plt.title("Analytical Heat Equation Solution")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            RESULTS_DIR,
            "exact_temperature.png"
        ),
        dpi=300
    )

    plt.close()

    # ==========================================
    # 2. PINN TEMPERATURE HEATMAP
    # ==========================================

    plt.figure(figsize=(9, 6))

    plt.imshow(
        predicted,
        extent=extent,
        origin="lower",
        aspect="auto",
        cmap="inferno"
    )

    plt.colorbar(label="Predicted Temperature")

    plt.xlabel("Time")
    plt.ylabel("Position")

    plt.title("PhysicsNet AI - PINN Prediction")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            RESULTS_DIR,
            "pinn_temperature.png"
        ),
        dpi=300
    )

    plt.close()

    # ==========================================
    # 3. ABSOLUTE ERROR HEATMAP
    # ==========================================

    plt.figure(figsize=(9, 6))

    plt.imshow(
        error,
        extent=extent,
        origin="lower",
        aspect="auto",
        cmap="viridis"
    )

    plt.colorbar(label="Absolute Error")

    plt.xlabel("Time")
    plt.ylabel("Position")

    plt.title("PINN Absolute Prediction Error")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            RESULTS_DIR,
            "absolute_error.png"
        ),
        dpi=300
    )

    plt.close()

    # ==========================================
    # 4. TEMPERATURE COMPARISON CURVES
    # ==========================================

    plt.figure(figsize=(10, 6))

    selected_times = [0.0, 0.5, 1.0]

    for target_time in selected_times:

        t_idx = np.argmin(
            np.abs(t_values - target_time)
        )

        plt.plot(
            x_values,
            exact[:, t_idx],
            label=f"Exact t={target_time}",
            linestyle="-"
        )

        plt.plot(
            x_values,
            predicted[:, t_idx],
            label=f"PINN t={target_time}",
            linestyle="--"
        )

    plt.xlabel("Position")
    plt.ylabel("Temperature")

    plt.title("PINN vs Analytical Solution")

    plt.legend()

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            RESULTS_DIR,
            "temperature_comparison.png"
        ),
        dpi=300
    )

    plt.close()

    print("\nGenerated Visualizations:")

    print("1. exact_temperature.png")
    print("2. pinn_temperature.png")
    print("3. absolute_error.png")
    print("4. temperature_comparison.png")

    print("\n========== VISUALIZATION COMPLETED ==========")


if __name__ == "__main__":

    visualize()