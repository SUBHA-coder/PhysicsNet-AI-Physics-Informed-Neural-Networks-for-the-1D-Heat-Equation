import torch
import torch.nn.functional as F

from src.physics import (
    physics_residual,
    initial_condition,
    boundary_condition
)


# ==========================================
# PHYSICS LOSS
# ==========================================

def physics_loss(model, x_f, t_f):

    """
    Enforce the heat equation at collocation points.
    """

    residual = physics_residual(
        model,
        x_f,
        t_f
    )

    return torch.mean(residual ** 2)


# ==========================================
# INITIAL CONDITION LOSS
# ==========================================

def initial_loss(model, x_i):

    """
    Enforce:
    u(x, 0) = sin(pi * x)
    """

    t_i = torch.zeros_like(x_i)

    inputs = torch.cat(
        [x_i, t_i],
        dim=1
    )

    predicted = model(inputs)

    expected = initial_condition(x_i)

    return F.mse_loss(
        predicted,
        expected
    )


# ==========================================
# BOUNDARY CONDITION LOSS
# ==========================================

def boundary_loss(model, t_b):

    """
    Enforce:
    u(0, t) = 0
    u(1, t) = 0
    """

    x_left = torch.zeros_like(t_b)
    x_right = torch.ones_like(t_b)

    left_inputs = torch.cat(
        [x_left, t_b],
        dim=1
    )

    right_inputs = torch.cat(
        [x_right, t_b],
        dim=1
    )

    left_prediction = model(left_inputs)
    right_prediction = model(right_inputs)

    left_expected = boundary_condition(
        x_left,
        t_b
    )

    right_expected = boundary_condition(
        x_right,
        t_b
    )

    left_loss = F.mse_loss(
        left_prediction,
        left_expected
    )

    right_loss = F.mse_loss(
        right_prediction,
        right_expected
    )

    return left_loss + right_loss


# ==========================================
# TOTAL PINN LOSS
# ==========================================

def total_loss(
    model,
    x_f,
    t_f,
    x_i,
    t_b,
    physics_weight=1.0,
    initial_weight=1.0,
    boundary_weight=1.0
):

    loss_p = physics_loss(
        model,
        x_f,
        t_f
    )

    loss_i = initial_loss(
        model,
        x_i
    )

    loss_b = boundary_loss(
        model,
        t_b
    )

    total = (
        physics_weight * loss_p
        + initial_weight * loss_i
        + boundary_weight * loss_b
    )

    return total, {
        "physics_loss": loss_p.item(),
        "initial_loss": loss_i.item(),
        "boundary_loss": loss_b.item()
    }