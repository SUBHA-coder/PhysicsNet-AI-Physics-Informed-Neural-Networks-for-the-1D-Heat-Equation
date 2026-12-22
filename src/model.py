import torch
import torch.nn as nn


class PINN(nn.Module):

    def __init__(
        self,
        input_dim=2,
        hidden_dim=64,
        hidden_layers=4,
        output_dim=1
    ):
        super().__init__()

        layers = []

        # Input layer
        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(nn.Tanh())

        # Hidden layers
        for _ in range(hidden_layers - 1):

            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.Tanh())

        # Output layer
        layers.append(nn.Linear(hidden_dim, output_dim))

        self.network = nn.Sequential(*layers)

        self._initialize_weights()

    def _initialize_weights(self):

        for layer in self.network:

            if isinstance(layer, nn.Linear):

                nn.init.xavier_normal_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, x):

        return self.network(x)


if __name__ == "__main__":

    model = PINN()

    print("\n========== PINN ARCHITECTURE ==========")
    print(model)

    total_params = sum(
        p.numel() for p in model.parameters()
    )

    print("\nTotal Trainable Parameters:", total_params)

    # Sample position and time
    x = torch.rand(5, 1)
    t = torch.rand(5, 1)

    inputs = torch.cat([x, t], dim=1)

    predictions = model(inputs)

    print("\nInput Shape:", inputs.shape)
    print("Output Shape:", predictions.shape)

    print("\nSample Temperature Predictions:")
    print(predictions.detach())

    print("\nPINN model initialized successfully!")
