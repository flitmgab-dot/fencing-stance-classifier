import os
import torch
import torchvision as tv
import torch.nn as nn
import torch.nn.functional as F
import lightning as L
from torch.utils.data import DataLoader

# --------------------
# SETTINGS
# --------------------
DATA_DIR = "./fencing_stance_dataset"
NUM_CLASSES = 2
BATCH_SIZE = 16
LEARNING_RATE = 0.001
NUM_EPOCHS = 10


class FencingStanceClassifier(L.LightningModule):
    def __init__(self):
        super().__init__()

        # Use a model that already knows how to recognize images
        self.model = tv.models.resnet18(weights=tv.models.ResNet18_Weights.DEFAULT)

        # Freeze the old model knowledge
        for param in self.model.parameters():
            param.requires_grad = False

        # Replace final layer with 2 choices: engarde or lunge
        num_features = self.model.fc.in_features
        self.model.fc = nn.Linear(num_features, NUM_CLASSES)

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        images, labels = batch
        outputs = self(images)
        loss = F.cross_entropy(outputs, labels)

        preds = torch.argmax(outputs, dim=1)
        acc = (preds == labels).float().mean()

        self.log("train_loss", loss, prog_bar=True)
        self.log("train_acc", acc, prog_bar=True)

        return loss

    def validation_step(self, batch, batch_idx):
        images, labels = batch
        outputs = self(images)
        loss = F.cross_entropy(outputs, labels)

        preds = torch.argmax(outputs, dim=1)
        acc = (preds == labels).float().mean()

        self.log("val_loss", loss, prog_bar=True)
        self.log("val_acc", acc, prog_bar=True)

    def configure_optimizers(self):
        # Only train the new final layer
        return torch.optim.Adam(self.model.fc.parameters(), lr=LEARNING_RATE)


def get_transforms(train=True):
    if train:
        return tv.transforms.Compose([
            tv.transforms.RandomResizedCrop(224),
            tv.transforms.RandomHorizontalFlip(),
            tv.transforms.ToTensor(),
            tv.transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    else:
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
    train_folder = os.path.join(DATA_DIR, "train")
    val_folder = os.path.join(DATA_DIR, "val")

    train_data = tv.datasets.ImageFolder(train_folder, transform=get_transforms(train=True))
    val_data = tv.datasets.ImageFolder(val_folder, transform=get_transforms(train=False))

    print("Classes found:", train_data.classes)

    train_loader = DataLoader(
        train_data,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2
    )

    val_loader = DataLoader(
        val_data,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2
    )

    model = FencingStanceClassifier()

    trainer = L.Trainer(
        max_epochs=NUM_EPOCHS,
        accelerator="auto",
        devices="auto"
    )

    trainer.fit(model, train_loader, val_loader)

    torch.save(model.state_dict(), "fencing_stance_model.pth")
    print("Saved model as fencing_stance_model.pth")


if __name__ == "__main__":
    main()