
import torch
import torch.nn as nn


class ShallowConvNet(nn.Module):
    """
    Shallow ConvNet for EEG classification.

    Input:
        (batch, channels, samples)

    Output:
        (batch, n_classes)
    """

    def __init__(
        self,
        n_channels,
        n_samples,
        n_classes=2,
        dropout=0.5
    ):
        super().__init__()

        self.temporal_conv = nn.Conv2d(
            in_channels=1,
            out_channels=40,
            kernel_size=(1, 25),
            padding=(0, 12),
            bias=False
        )

        self.spatial_conv = nn.Conv2d(
            in_channels=40,
            out_channels=40,
            kernel_size=(n_channels, 1),
            bias=False
        )

        self.batch_norm = nn.BatchNorm2d(40)

        self.pool = nn.AvgPool2d(
            kernel_size=(1, 75),
            stride=(1, 15)
        )

        self.dropout = nn.Dropout(dropout)

        pooled_samples = ((n_samples - 75) // 15) + 1

        if pooled_samples <= 0:
            raise ValueError("Input recording is too short.")

        self.classifier = nn.Linear(
            40 * pooled_samples,
            n_classes
        )

    def forward(self, x):

        # Input: (batch, channels, samples)
        x = x.unsqueeze(1)

        x = self.temporal_conv(x)
        x = self.spatial_conv(x)

        x = self.batch_norm(x)

        # Squaring nonlinearity
        x = torch.square(x)

        # Average pooling
        x = self.pool(x)

        # Logarithmic nonlinearity
        x = torch.log(torch.clamp(x, min=1e-6))

        x = self.dropout(x)

        x = torch.flatten(x, start_dim=1)

        return self.classifier(x)
