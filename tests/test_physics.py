import torch

from src.physics import (
    initial_condition,
    boundary_condition,
    analytical_solution,
    physics_residual,
)


# ==========================================
# TEST INITIAL CONDITION
# ==========================================

def test_initial_condition():

    x = torch.linspace(0, 1, 5).reshape(-1, 1)

    u = initial_condition(x)

    print("\nInitial Condition:")
    print(u)


# ==========================================
# TEST BOUNDARY CONDITION
# ==========================================

def test_boundary_condition():

    x = torch.zeros(5, 1)
    t = torch.linspace(0, 1, 5).reshape(-1, 1)

    u = boundary_condition(x, t)

    print("\nBoundary Condition:")
    print(u)


# ==========================================
# TEST ANALYTICAL SOLUTION
# ==========================================

def test_analytical_solution():

    x = torch.linspace(0, 1, 5).reshape(-1, 1)

    t = torch.ones_like(x) * 0.5

    u = analytical_solution(x, t)

    print("\nAnalytical Solution at t=0.5:")
    print(u)


# ==========================================
# TEST PHYSICS RESIDUAL
# ==========================================

class ExactSolutionModel(torch.nn.Module):

    def forward(self, inputs):

        x = inputs[:, 0:1]
        t = inputs[:, 1:2]

        return analytical_solution(x, t)


def test_physics_residual():

    model = ExactSolutionModel()

    x = torch.rand(100, 1)
    t = torch.rand(100, 1)

    residual = physics_residual(model, x, t)

    print("\nMaximum Physics Residual:")
    print(torch.max(torch.abs(residual)).item())

    assert torch.max(torch.abs(residual)).item() < 1e-5


# ==========================================
# RUN ALL TESTS
# ==========================================

if __name__ == "__main__":

    test_initial_condition()

    test_boundary_condition()

    test_analytical_solution()

    test_physics_residual()

    print("\nAll physics tests passed!")
