import torch
import torch.nn as nn
import torch.optim as optim

from utils.dataset_loader import DatasetLoader
from models.cnn_model import CNNModel
from training.trainer import Trainer


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Load data
    loader = DatasetLoader(
        data_dir="./data",
        batch_size=32,
        image_size=128
    )

    train_loader, val_loader, classes = loader.get_loaders()

    print("Classes:", classes)

    # Model
    model = CNNModel(num_classes=len(classes))

    # Loss
    criterion = nn.CrossEntropyLoss()

    # Optimizer
    optimizer = optim.Adam(
        model.parameters(),
        lr=0.001
    )

    # Trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device
    )

    trainer.fit(epochs=2)

    # Save model
    torch.save(model.state_dict(), "cnn_model.pth")

    print("\nModel saved!")


if __name__ == "__main__":
    main()