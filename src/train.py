import os
import random

import numpy as np
import torch

from src.model import PINN
from src.losses import total_loss


# ==========================================
# CONFIGURATION
# ==========================================

SEED = 42
EPOCHS = 3000
LEARNING_RATE = 0.001

N_PHYSICS = 1000
N_INITIAL = 200
N_BOUNDARY = 200

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==========================================
# REPRODUCIBILITY
# ==========================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==========================================
# GENERATE TRAINING POINTS
# ==========================================

def generate_training_points():

    # Interior physics collocation points
    x_f = torch.rand(N_PHYSICS, 1, device=DEVICE)
    t_f = torch.rand(N_PHYSICS, 1, device=DEVICE)

    # Initial condition points
    x_i = torch.rand(N_INITIAL, 1, device=DEVICE)

    # Boundary condition time points
    t_b = torch.rand(N_BOUNDARY, 1, device=DEVICE)

    return x_f, t_f, x_i, t_b


# ==========================================
# TRAINING FUNCTION
# ==========================================

def train():

    set_seed(SEED)

    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    model = PINN().to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    # Generate collocation points once
    x_f, t_f, x_i, t_b = generate_training_points()

    history = []

    print("\n========== PHYSICSNET AI TRAINING ==========")
    print("Device:", DEVICE)
    print("Epochs:", EPOCHS)
    print("Learning Rate:", LEARNING_RATE)

    for epoch in range(1, EPOCHS + 1):

        model.train()

        optimizer.zero_grad()

        loss, components = total_loss(
            model,
            x_f,
            t_f,
            x_i,
            t_b
        )

        # Check numerical stability
        if not torch.isfinite(loss).item():
            raise RuntimeError(
                f"Non-finite loss detected at epoch {epoch}"
            )

        loss.backward()

        optimizer.step()

        history.append({
            "epoch": epoch,
            "total_loss": loss.item(),
            "physics_loss": components["physics_loss"],
            "initial_loss": components["initial_loss"],
            "boundary_loss": components["boundary_loss"]
        })

        if epoch == 1 or epoch % 100 == 0:

            print(
                f"Epoch [{epoch}/{EPOCHS}] "
                f"Total: {loss.item():.6f} | "
                f"Physics: {components['physics_loss']:.6f} | "
                f"Initial: {components['initial_loss']:.6f} | "
                f"Boundary: {components['boundary_loss']:.6f}"
            )

    # ==========================================
    # SAVE TRAINED MODEL
    # ==========================================

    model_path = "models/pinn_heat_equation.pt"

    torch.save(
        model.state_dict(),
        model_path
    )

    print("\nModel saved to:", model_path)

    # ==========================================
    # SAVE TRAINING HISTORY
    # ==========================================

    import pandas as pd

    history_df = pd.DataFrame(history)

    history_path = "results/training_history.csv"

    history_df.to_csv(
        history_path,
        index=False
    )

    print("Training history saved to:", history_path)

    print("\n========== TRAINING COMPLETED ==========")

    return model, history_df


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    train()