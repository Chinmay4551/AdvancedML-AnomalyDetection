
import torch
import torch.nn as nn
import torch.nn.functional as F


class ContrastiveEncoder(nn.Module):
    """
    Temporal CNN encoder for self-supervised
    contrastive learning on multivariate time series.

    Input:
        [batch_size, sequence_length, input_dim]

    Outputs:
        representation: [batch_size, representation_dim]
        projection:     [batch_size, projection_dim]
    """

    def __init__(
        self,
        input_dim=25,
        hidden_dim=64,
        representation_dim=64,
        projection_dim=32
    ):
        super().__init__()

        # ---------------------------------------------
        # TEMPORAL ENCODER
        # ---------------------------------------------

        self.encoder = nn.Sequential(

            nn.Conv1d(
                in_channels=input_dim,
                out_channels=hidden_dim,
                kernel_size=5,
                padding=2
            ),

            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),

            nn.Conv1d(
                in_channels=hidden_dim,
                out_channels=hidden_dim,
                kernel_size=5,
                padding=2
            ),

            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),

            nn.Conv1d(
                in_channels=hidden_dim,
                out_channels=representation_dim,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm1d(representation_dim),
            nn.ReLU()
        )

        # ---------------------------------------------
        # GLOBAL TEMPORAL POOLING
        # ---------------------------------------------

        self.pool = nn.AdaptiveAvgPool1d(1)

        # ---------------------------------------------
        # PROJECTION HEAD
        # ---------------------------------------------

        self.projection_head = nn.Sequential(

            nn.Linear(
                representation_dim,
                representation_dim
            ),

            nn.ReLU(),

            nn.Linear(
                representation_dim,
                projection_dim
            )
        )

    def encode(self, x):
        """
        Obtain a learned time-series representation
        without applying the projection head.
        """

        # [B, T, F] -> [B, F, T]
        x = x.transpose(1, 2)

        features = self.encoder(x)

        # [B, representation_dim, T] -> [B, representation_dim]
        representation = self.pool(
            features
        ).squeeze(-1)

        return representation

    def forward(self, x):
        """
        Returns:
            representation: 64-dimensional
            projection: 32-dimensional, normalized
        """

        representation = self.encode(x)

        projection = self.projection_head(
            representation
        )

        projection = F.normalize(
            projection,
            p=2,
            dim=-1
        )

        return representation, projection


# ============================================================
# ARCHITECTURE TEST
# ============================================================

if __name__ == "__main__":

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = ContrastiveEncoder(
        input_dim=25,
        hidden_dim=64,
        representation_dim=64,
        projection_dim=32
    ).to(device)

    x = torch.randn(
        32,
        100,
        25,
        device=device
    )

    representation, projection = model(x)

    print("\n===== CONTRASTIVE ENCODER TEST =====")

    print("Device:", device)
    print("Input:", x.shape)
    print("Representation:", representation.shape)
    print("Projection:", projection.shape)

    parameter_count = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("Trainable parameters:", parameter_count)

    assert representation.shape == (32, 64)
    assert projection.shape == (32, 32)

    projection_norm = torch.linalg.vector_norm(
        projection,
        dim=-1
    )

    assert torch.allclose(
        projection_norm,
        torch.ones_like(projection_norm),
        atol=1e-5
    )

    print("Contrastive Encoder test PASSED!")
