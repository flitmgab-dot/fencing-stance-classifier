import os
import torch
import torchvision as tv
import torch.nn as nn
from torch.utils.data import DataLoader

DATA_DIR = "./fencing_stance_dataset"
MODEL_PATH = "fencing_stance_model.pth"
BATCH_SIZE = 16


class FencingStanceClassifier(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = tv.models.resnet18(weights=tv.models.ResNet18_Weights.DEFAULT)
        num_features = self.model.fc.in_features
        self.model.fc = nn.Linear(num_features, 2)

    def forward(self, x):
        return self.model(x)


def get_test_transforms():
    return tv.transforms.Compose([
        tv.transforms.Resize(256),
        tv.transforms.CenterCrop(224),
        tv.transforms.ToTensor(),
        tv.transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


def main():
    val_folder = "test"

    test_data = tv.datasets.ImageFolder(
        val_folder,
        transform=get_test_transforms()
    )

    test_loader = DataLoader(
        test_data,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    print("Testing on classes:", test_data.classes)
    print("Number of test images:", len(test_data))

    model = FencingStanceClassifier()
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            predictions = torch.argmax(outputs, dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    accuracy = correct / total

    print("Correct:", correct)
    print("Total:", total)
    print("Test accuracy:", round(accuracy * 100, 2), "%")


if __name__ == "__main__":
    main()