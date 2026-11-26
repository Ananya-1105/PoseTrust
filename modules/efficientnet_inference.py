"""
PoseTrust - EfficientNet-B0 Visual Inference
"""

from functools import lru_cache

import torch
from torch import nn

from PIL import Image

from torchvision import transforms
from torchvision.models import efficientnet_b0
from torchvision.transforms import InterpolationMode

from modules.model_registry import (
    DEVICE,
    get_model_path,
    CLASS_NAMES
)


# Image preprocessing

image_transform = transforms.Compose([

    transforms.Resize(
        (224, 224),
        interpolation=InterpolationMode.BILINEAR,
        antialias=True
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

])


# Load trained model only once

@lru_cache(maxsize=1)
def load_efficientnet():

    model = efficientnet_b0(weights=None)

    input_features = model.classifier[1].in_features

    model.classifier[1] = nn.Linear(
        input_features,
        2
    )

    state = torch.load(
        get_model_path("efficientnet_b0"),
        map_location="cpu",
        weights_only=True
    )

    # Support plain state dictionaries and checkpoints

    if "model_state_dict" in state:

        state = state["model_state_dict"]

    elif "state_dict" in state:

        state = state["state_dict"]

    model.load_state_dict(
        state,
        strict=True
    )

    model.to(DEVICE)

    model.eval()

    return model


# Image classification

def predict_efficientnet(image):

    model = load_efficientnet()

    if not isinstance(image, Image.Image):

        image = Image.open(image)

    image = image.convert("RGB")

    tensor = image_transform(image)

    tensor = tensor.unsqueeze(0).to(DEVICE)

    with torch.inference_mode():

        logits = model(tensor)

        probabilities = torch.softmax(
            logits,
            dim=1
        )[0]

    fake_score = float(probabilities[0])

    real_score = float(probabilities[1])

    prediction = int(
        probabilities.argmax()
    )

    return {

        "model": "EfficientNet-B0",

        "class_id": prediction,

        "prediction": CLASS_NAMES[prediction],

        "fake_score": fake_score,

        "real_score": real_score

    }


if __name__ == "__main__":

    model = load_efficientnet()

    print("EfficientNet-B0: LOADED")

    print(
        "Parameters:",
        sum(p.numel() for p in model.parameters())
    )

    print("Device:", DEVICE)

    image = Image.new("RGB", (128, 128))

    print("Synthetic input test:")

    print(predict_efficientnet(image))