import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


class DatasetLoader:
    def __init__(
        self,
        data_dir="./data",
        batch_size=32,
        image_size=128
    ):
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.image_size = image_size

        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.5, 0.5, 0.5],
                std=[0.5, 0.5, 0.5]
            )
        ])

    def get_loaders(self):
        train_dataset = datasets.CIFAR10(
            root="./data",
            train=True,
            download=True,
            transform=self.transform
        )

        test_dataset = datasets.CIFAR10(
            root="./data",
            train=False,
            download=True,
            transform=self.transform
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=self.batch_size,
            shuffle=False
        )

        return train_loader, test_loader, train_dataset.classes

        # train_dataset = datasets.ImageFolder(
        #     root=f"{self.data_dir}/train",
        #     transform=self.transform
        # )

        # val_dataset = datasets.ImageFolder(
        #     root=f"{self.data_dir}/val",
        #     transform=self.transform
        # )

        # train_loader = DataLoader(
        #     train_dataset,
        #     batch_size=self.batch_size,
        #     shuffle=True
        # )

        # val_loader = DataLoader(
        #     val_dataset,
        #     batch_size=self.batch_size,
        #     shuffle=False
        # )

        # return train_loader, val_loader, train_dataset.classes