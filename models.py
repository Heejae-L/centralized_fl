import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.net(x.view(x.size(0), -1))


class MNIST2NN(nn.Module):
    """FedAvg paper MNIST 2NN: 784-200-200-10, 199,210 parameters."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 200),
            nn.ReLU(),
            nn.Linear(200, 200),
            nn.ReLU(),
            nn.Linear(200, 10),
        )

    def forward(self, x):
        return self.net(x)


class MNISTCNN(nn.Module):
    """FedAvg paper MNIST CNN: two 5x5 conv layers, FC 512, softmax logits."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 512),
            nn.ReLU(),
            nn.Linear(512, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class CIFAR10CNN(nn.Module):
    """CIFAR-10 CNN matching the TensorFlow tutorial-style model used by FedAvg."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 6 * 6, 384),
            nn.ReLU(),
            nn.Linear(384, 192),
            nn.ReLU(),
            nn.Linear(192, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def count_parameters(model: nn.Module):
    return sum(param.numel() for param in model.parameters())


def build_model(model_name: str, input_dim: int, hidden_dim: int, num_classes: int):
    if model_name == "mlp":
        return MLP(input_dim=input_dim, hidden_dim=hidden_dim, num_classes=num_classes)
    if model_name == "mnist_2nn":
        return MNIST2NN()
    if model_name == "mnist_cnn":
        return MNISTCNN()
    if model_name == "cifar10_cnn":
        return CIFAR10CNN()
    raise ValueError(f"Unsupported model: {model_name}")
