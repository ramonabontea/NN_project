import torch
from PIL import Image
from torchvision import transforms

from models.cnn_model import CNNModel


class Predictor:

    def __init__(self, model_path, classes):

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.classes = classes

        self.model = CNNModel(num_classes=len(classes))

        self.model.load_state_dict(
            torch.load(model_path, map_location=self.device)
        )

        self.model.to(self.device)
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize(
                [0.5, 0.5, 0.5],
                [0.5, 0.5, 0.5]
            )
        ])

    def predict(self, image_path):

        image = Image.open(image_path).convert("RGB")

        image = self.transform(image)
        image = image.unsqueeze(0).to(self.device)

        with torch.no_grad():

            outputs = self.model(image)

            _, predicted = torch.max(outputs, 1)

        return self.classes[predicted.item()]


if __name__ == "__main__":

    classes = ["cat", "dog"]

    predictor = Predictor(
        model_path="cnn_model.pth",
        classes=classes
    )

    result = predictor.predict("test.jpg")

    print("Prediction:", result)