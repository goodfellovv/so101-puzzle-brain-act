"""Visual modules for enrollment by example, without changing joint-space weights."""

from torch import nn
from torch.nn import functional as F


class DepthEncoder(nn.Module):
    """Use spatial RGB features in the gripper rather than a texture-specific code."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(3, 10, 4, 2, 1),
            nn.SiLU(),
            nn.Conv2d(10, 16, 3, 2, 1),
            nn.SiLU(),
            nn.Conv2d(16, 24, 3, 2, 1),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(24 * 5 * 5, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    @staticmethod
    def features(rgb):
        return F.avg_pool2d(rgb, 3) * 3 - 1.2

    def forward(self, rgb):
        return self.layers(self.features(rgb))
