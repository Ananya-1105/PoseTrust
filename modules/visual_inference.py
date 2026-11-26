"""
PoseTrust - Unified Visual Detection Engine
"""

import time
import numpy as np

from PIL import Image

from modules.efficientnet_inference import (
    predict_efficientnet
)

from modules.vit_inference import (
    extract_vit_features
)

from modules.fft_features import (
    extract_fft_features
)

from modules.classifier_engine import (
    predict_classifier
)


def analyze_image(
    image,
    include_research_models=True
):

    start = time.perf_counter()

    if not isinstance(image, Image.Image):

        image = Image.open(image)

    image = image.convert("RGB")

    # Standardize face crop to native dataset size

    image = image.resize(

        (128, 128),

        Image.Resampling.BILINEAR

    )

    results = {}


    # Primary detector

    results["efficientnet"] = (

        predict_efficientnet(image)

    )


    # Optional research branches

    if include_research_models:

        vit_features = extract_vit_features(
            image
        )

        fft_features = extract_fft_features(
            image
        )

        fusion_features = np.concatenate([

            vit_features,

            fft_features

        ])

        assert fusion_features.shape == (1080,)

        results["vit"] = predict_classifier(

            vit_features,

            "vit_classifier"

        )

        results["fft"] = predict_classifier(

            fft_features,

            "fft_classifier"

        )

        results["fusion"] = predict_classifier(

            fusion_features,

            "fusion_classifier"

        )


    return {

        "predictions": results,

        "primary_detector": "efficientnet",

        "processing_time_seconds": round(

            time.perf_counter() - start,

            4

        )

    }


if __name__ == "__main__":

    import json
    import sys

    if len(sys.argv) > 1:

        image = Image.open(sys.argv[1])

    else:

        rng = np.random.default_rng(42)

        image = Image.fromarray(

            rng.integers(

                0, 256,

                size=(128, 128, 3),

                dtype=np.uint8

            )

        )

        print("Synthetic input smoke test only.")

    result = analyze_image(image)

    print(json.dumps(
        result,
        indent=4
    ))

    print("Unified Visual Inference: PASSED")