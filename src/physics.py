import torch
import numpy as np


# ==========================================
# PHYSICAL CONSTANTS
# ==========================================

ALPHA = 0.01

X_MIN = 0.0
X_MAX = 1.0

T_MIN = 0.0
T_MAX = 1.0


# ==========================================
# INITIAL CONDITION
# ==========================================

def initial_condition(x):

    """
    Temperature distribution at time t = 0.

    u(x, 0) = sin(pi * x)
    """

    return torch.sin(torch.pi * x)


# ==========================================
# BOUNDARY CONDITIONS
# ==========================================

def boundary_condition(x, t):

    """
    Temperature at both ends of the rod.

    u(0, t) = 0
    u(1, t) = 0
    """

    return torch.zeros_like(x)


# ==========================================
# ANALYTICAL SOLUTION
# ==========================================

def analytical_solution(x, t):

    """
    Exact solution of the 1D heat equation.

    u(x,t) = exp(-alpha*pi²*t) * sin(pi*x)
    """

    return (
        torch.exp(-ALPHA * torch.pi**2 * t)
        * torch.sin(torch.pi * x)
    )


# ==========================================
# PHYSICS RESIDUAL
# ==========================================

def physics_residual(model, x, t):

    """
    Compute the PDE residual:

    residual = du/dt - alpha * d²u/dx²

    For a perfect solution:
    residual = 0
    """

    x = x.clone().detach().requires_grad_(True)
    t = t.clone().detach().requires_grad_(True)

    # Neural network prediction
    inputs = torch.cat([x, t], dim=1)

    u = model(inputs)

    # First derivative with respect to time
    u_t = torch.autograd.grad(
        u,
        t,
        grad_outputs=torch.ones_like(u),
        create_graph=True
    )[0]

    # First derivative with respect to position
    u_x = torch.autograd.grad(
        u,
        x,
        grad_outputs=torch.ones_like(u),
        create_graph=True
    )[0]

    # Second derivative with respect to position
    u_xx = torch.autograd.grad(
        u_x,
        x,
        grad_outputs=torch.ones_like(u_x),
        create_graph=True
    )[0]

    # Heat equation residual
    residual = u_t - ALPHA * u_xx

    return residual