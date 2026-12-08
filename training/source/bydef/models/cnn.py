"""Small CNNs sized for single-GPU FL (CIFAR/FEMNIST-class, manuscript caps).

Two compact architectures cover all supported datasets: a LeNet-style net for
28x28 grayscale inputs (MNIST/Fashion-MNIST/FEMNIST) and a small VGG-ish CNN for
32x32 RGB inputs (CIFAR-10).  Model scale is intentionally capped so 100-500
virtual clients fit the 32 GB envelope.
"""

import torch.nn as nn
import torch.nn.functional as F


class SmallCNN(nn.Module):
    """LeNet-style CNN for 28x28 grayscale images."""

    def __init__(self, in_channels: int = 1, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 32, 5, padding=2)
        self.conv2 = nn.Conv2d(32, 64, 5, padding=2)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


class CifarCNN(nn.Module):
    """Small VGG-style CNN for 32x32 RGB images."""

    def __init__(self, in_channels: int = 3, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(64 * 8 * 8, 128), nn.ReLU(), nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.flatten(1)
        return self.classifier(x)


class DpConvNet(nn.Module):
    """Compact GroupNorm CNN for per-example-gradient private training.

    The publication privacy mechanism adds isotropic Gaussian noise to every
    released DP-SGD step.  The former CIFAR model put most of its roughly half
    million parameters in one dense layer, needlessly increasing the L2 norm
    of that noise.  This fully convolutional model keeps useful image capacity
    while reducing the released parameter dimension by more than an order of
    magnitude.  GroupNorm is sample-local (unlike BatchNorm) and is supported
    by Opacus' per-sample gradient implementation.
    """

    def __init__(self, in_channels: int = 3, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 8, 3, padding=1, bias=False),
            nn.GroupNorm(4, 8),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1, bias=False),
            nn.GroupNorm(4, 16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 24, 3, padding=1, bias=False),
            nn.GroupNorm(6, 24),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(24, num_classes)

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x.flatten(1))


class DpLinearNet(nn.Module):
    """Low-dimensional public-feature classifier for private DFL.

    Adaptive average pooling is fixed, data-independent preprocessing.  Only
    the multinomial head is trained and exchanged (1,930 parameters on
    CIFAR-10), keeping the Gaussian mechanism's vector noise commensurate with
    the clipped signal.  Every compared publication method uses this same
    model; the choice favors a meaningful protocol study over non-private
    model capacity.
    """

    def __init__(self, in_channels: int = 3, num_classes: int = 10):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d((8, 8))
        self.classifier = nn.Linear(in_channels * 8 * 8, num_classes)

    def forward(self, x):
        return self.classifier(self.pool(x).flatten(1))
