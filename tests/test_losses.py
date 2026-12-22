import torch

from src.model import PINN
from src.losses import total_loss


def test_pinn_losses():

    torch.manual_seed(42)

    model = PINN()

    # Physics collocation points
    x_f = torch.rand(100, 1)
    t_f = torch.rand(100, 1)

    # Initial condition points
    x_i = torch.rand(50, 1)

    # Boundary condition points
    t_b = torch.rand(50, 1)

    loss, components = total_loss(
        model,
        x_f,
        t_f,
        x_i,
        t_b
    )

    print("\n========== PINN LOSS TEST ==========")

    print("Physics Loss:", components["physics_loss"])
    print("Initial Loss:", components["initial_loss"])
    print("Boundary Loss:", components["boundary_loss"])

    print("\nTotal Loss:", loss.item())

    # Verify numerical stability
    assert torch.isfinite(loss).item()

    # Verify gradients propagate to model parameters
    loss.backward()

    gradients = [
        parameter.grad
        for parameter in model.parameters()
        if parameter.grad is not None
    ]

    assert len(gradients) > 0

    assert all(
        torch.isfinite(gradient).all().item()
        for gradient in gradients
    )

    print("\nAll PINN loss tests passed!")


if __name__ == "__main__":

    test_pinn_losses()