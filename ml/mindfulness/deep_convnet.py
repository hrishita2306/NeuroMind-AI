
import torch
import torch.nn as nn


class DeepConvNet(nn.Module):
    """
    Deep ConvNet inspired by the architecture in Shang et al. (2023).

    Input:
        (batch_size, channels, samples)

    Output:
        (batch_size, n_classes)
    """

    def __init__(
        self,
        n_channels,
        n_samples,
        n_classes=4,
        dropout_rate=0.5
    ):
        super().__init__()

        self.temporal_conv = nn.Conv2d(
            1, 25,
            kernel_size=(1, 10),
            bias=False
        )

        self.spatial_conv = nn.Conv2d(
            25, 25,
            kernel_size=(n_channels, 1),
            bias=False
        )

        self.pool1 = nn.AvgPool2d(
            kernel_size=(1, 3),
            stride=(1, 3)
        )

        self.block2 = nn.Sequential(
            nn.Conv2d(25, 50, kernel_size=(1, 10)),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 3), stride=(1, 3)),
            nn.Dropout(dropout_rate)
        )

        self.block3 = nn.Sequential(
            nn.Conv2d(50, 100, kernel_size=(1, 10)),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 3), stride=(1, 3)),
            nn.Dropout(dropout_rate)
        )

        self.block4 = nn.Sequential(
            nn.Conv2d(100, 200, kernel_size=(1, 10)),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 3), stride=(1, 3)),
            nn.Dropout(dropout_rate)
        )

        # Calculate flattened feature size automatically.
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_samples)

            dummy = self.temporal_conv(dummy)
            dummy = self.spatial_conv(dummy)
            dummy = self.pool1(dummy)
            dummy = self.block2(dummy)
            dummy = self.block3(dummy)
            dummy = self.block4(dummy)

            flattened_size = dummy.flatten(start_dim=1).shape[1]

        self.classifier = nn.Linear(
            flattened_size,
            n_classes
        )

    def forward(self, x):

        # (batch, channels, samples)
        x = x.unsqueeze(1)

        x = self.temporal_conv(x)
        x = self.spatial_conv(x)

        x = self.pool1(x)

        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)

        x = torch.flatten(x, start_dim=1)

        return self.classifier(x)
