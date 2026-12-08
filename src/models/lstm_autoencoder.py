
import torch
import torch.nn as nn


class LSTMAutoencoder(nn.Module):
    """
    Sequence-to-sequence LSTM Autoencoder.

    Input:
        [batch_size, sequence_length, input_dim]

    Output:
        [batch_size, sequence_length, input_dim]
    """

    def __init__(
        self,
        input_dim=25,
        hidden_dim=64,
        latent_dim=32,
        num_layers=2
    ):
        super().__init__()

        # Encoder compresses the input sequence.
        self.encoder = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True
        )

        # Map the final encoder state to a latent vector.
        self.to_latent = nn.Linear(
            hidden_dim,
            latent_dim
        )

        # Decoder reconstructs the original sequence
        # from the compressed representation.
        self.decoder = nn.LSTM(
            input_size=latent_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True
        )

        self.output_layer = nn.Linear(
            hidden_dim,
            input_dim
        )

    def forward(self, x):
        # x: [B, T, input_dim]

        _, (hidden, _) = self.encoder(x)

        # Final hidden state of the last LSTM layer.
        context = hidden[-1]

        # Compressed representation: [B, latent_dim]
        latent = self.to_latent(context)

        # Repeat latent vector for every time step.
        decoder_input = latent.unsqueeze(1).repeat(
            1,
            x.size(1),
            1
        )

        # Reconstruct the sequence.
        decoded, _ = self.decoder(decoder_input)

        reconstructed = self.output_layer(decoded)

        return reconstructed


if __name__ == "__main__":

    model = LSTMAutoencoder(input_dim=25)

    x = torch.randn(32, 100, 25)

    output = model(x)

    print("Input shape:", x.shape)
    print("Output shape:", output.shape)

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("Trainable parameters:", parameters)

    assert output.shape == x.shape

    print("LSTM Autoencoder test PASSED!")
