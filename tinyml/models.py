"""Model definitions. TinyCNN is the course's architecture, unchanged."""
import torch
import torch.nn as nn
import torchvision


class TinyCNN(nn.Module):
    """The provided TinyCNN. Widths are arguments only so structured pruning can build a
    narrower copy with the same layers in the same order; the defaults are the original."""

    def __init__(self, num_classes=10, c1=16, c2=32, hidden=64):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, c1, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(c1, c2, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(c2 * 8 * 8, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


class TinyCNNFlat(TinyCNN):
    """Same layers and weights as TinyCNN. Only the flatten call differs: PyTorch's INT8
    tensors do not support .view() here, so the PyTorch INT8 path uses torch.flatten."""

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


def tinycnn_widths(model):
    return (model.features[0].out_channels, model.features[3].out_channels,
            model.classifier[0].out_features)


def to_flat(model):
    c1, c2, h = tinycnn_widths(model)
    flat = TinyCNNFlat(c1=c1, c2=c2, hidden=h)
    flat.load_state_dict(model.state_dict())
    return flat.eval()


def resnet50_cifar(pretrained=True, num_classes=10):
    weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    m = torchvision.models.resnet50(weights=weights)
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m
