"""Model definition."""

from torch import Tensor, nn


class SoftmaxRegression(nn.Module):
    """
    Multi-class softmax regression model.

    Input: image tensor (N, 1, 28, 28)
    Output: raw logits (N, num_classes)
    """

    def __init__(self, input_dim: int = 28 * 28, num_classes: int = 10) -> None:
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear = nn.Linear(input_dim, num_classes)

    def forward(self, x: Tensor) -> Tensor:
        x = self.flatten(x)
        logits = self.linear(x)
        # Do not apply softmax here.
        # nn.CrossEntropyLoss expects raw logits and applies the needed operation internally.
        return logits
