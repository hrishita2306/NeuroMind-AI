
import torch

from ml.mindfulness.shallow_convnet import ShallowConvNet
from ml.mindfulness.deep_convnet import DeepConvNet

# Temporary shape test only — not real EEG training
batch_size = 8
channels = 32
samples = 1000
classes = 2

X = torch.randn(batch_size, channels, samples)

shallow = ShallowConvNet(
    n_channels=channels,
    n_samples=samples,
    n_classes=classes
)

deep = DeepConvNet(
    n_channels=channels,
    n_samples=samples,
    n_classes=classes
)

print("Shallow ConvNet output:", shallow(X).shape)
print("Deep ConvNet output:", deep(X).shape)
