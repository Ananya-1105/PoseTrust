"""
PoseTrust - Frozen Vision Transformer Inference
"""

from functools import lru_cache

import numpy as np
import torch

from torch import nn
from PIL import Image

from torchvision.models import vit_b_16

from modules.model_registry import (
    DEVICE,
    get_model_path
)

from modules.efficientnet_inference import (
    image_transform
)


@lru_cache(maxsize=1)
def load_vit():

    model = vit_b_16(weights=None)

    model.heads = nn.Identity()

    state = torch.load(

        get_model_path("vit_backbone"),

        map_location="cpu",

        weights_only=True

    )

    model.load_state_dict(
        state,
        strict=True
    )

    for parameter in model.parameters():

        parameter.requires_grad = False

    model.to(DEVICE)

    model.eval()

    return model


def extract_vit_features(image):

    model = load_vit()

    if not isinstance(image, Image.Image):

        image = Image.open(image)

    image = image.convert("RGB")

    tensor = image_transform(image)

    tensor = tensor.unsqueeze(0).to(DEVICE)

    with torch.inference_mode():

        features = model(tensor)

    features = (
        features.float()
        .cpu()
        .numpy()
        .reshape(-1)
    )

    assert features.shape == (768,)

    assert np.isfinite(features).all()

    return features


if __name__ == "__main__":

    model = load_vit()

    print("ViT-B/16: LOADED")

    print(
        "Parameters:",
        sum(p.numel() for p in model.parameters())
    )

    image = Image.new("RGB", (128, 128))

    features = extract_vit_features(image)

    print("Feature Shape:", features.shape)

    print("Feature Type:", features.dtype)

    print("ViT Inference: PASSED")