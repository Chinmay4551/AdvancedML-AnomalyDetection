
import math

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()

        positions = torch.arange(max_len).unsqueeze(1)

        frequencies = torch.exp(
            torch.arange(0, d_model, 2)
            * (-math.log(10000.0) / d_model)
        )

        pe = torch.zeros(max_len, d_model)

        pe[:, 0::2] = torch.sin(positions * frequencies)
        pe[:, 1::2] = torch.cos(positions * frequencies)

        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class MaskedTimeSeriesTransformer(nn.Module):
    def __init__(
        self,
        input_dim=25,
        d_model=64,
        nhead=4,
        num_layers=2,
        dropout=0.1
    ):
        super().__init__()

        self.input_projection = nn.Linear(input_dim, d_model)

        self.positional_encoding = PositionalEncoding(d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=128,
            dropout=dropout,
            batch_first=True
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False
        )

        self.reconstruction_head = nn.Linear(d_model, input_dim)

        # Trainable embedding that represents a hidden time step
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d_model))

    def forward(self, x, mask=None):
        z = self.input_projection(x)

        if mask is not None:
            z = torch.where(
                mask.unsqueeze(-1),
                self.mask_token.expand_as(z),
                z
            )

        z = self.positional_encoding(z)
        z = self.encoder(z)

        return self.reconstruction_head(z)


if __name__ == "__main__":
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = MaskedTimeSeriesTransformer().to(device)

    x = torch.randn(32, 100, 25, device=device)

    mask = torch.rand(32, 100, device=device) < 0.15

    output = model(x, mask)

    print("Input shape:", x.shape)
    print("Mask shape:", mask.shape)
    print("Output shape:", output.shape)
    print("Model device:", next(model.parameters()).device)

    parameters = sum(
        p.numel() for p in model.parameters()
    )

    print("Trainable parameters:", parameters)
