"""
PoseTrust - Portable Logistic Regression Engine
"""

from functools import lru_cache

import numpy as np

from scipy.special import expit

from modules.model_registry import (
    get_model_path,
    CLASS_NAMES
)


@lru_cache(maxsize=None)
def load_classifier(model_name):

    with np.load(

        get_model_path(model_name),

        allow_pickle=False

    ) as artifact:

        parameters = {

            key: artifact[key].copy()

            for key in artifact.files

        }

    assert np.array_equal(
        parameters["classes"],
        [0, 1]
    )

    assert (
        parameters["scaler_scale"] > 0
    ).all()

    return parameters


def predict_classifier(features, model_name):

    parameters = load_classifier(model_name)

    features = np.asarray(

        features,

        dtype=np.float64

    ).reshape(1, -1)

    assert features.shape[1] == len(

        parameters["scaler_mean"]

    )

    assert np.isfinite(features).all()

    scaled = (

        features

        - parameters["scaler_mean"]

    ) / parameters["scaler_scale"]

    logits = (

        scaled @ parameters["coefficients"].T

        + parameters["intercept"]

    )

    logit = float(logits.ravel()[0])

    fake_score = float(expit(-logit))

    real_score = float(expit(logit))

    class_id = int(logit > 0)

    return {

        "model": model_name,

        "class_id": class_id,

        "prediction": CLASS_NAMES[class_id],

        "fake_score": fake_score,

        "real_score": real_score

    }


if __name__ == "__main__":

    configurations = {

        "vit_classifier": 768,

        "fft_classifier": 312,

        "fusion_classifier": 1080

    }

    for name, dimension in configurations.items():

        parameters = load_classifier(name)

        assert len(
            parameters["scaler_mean"]
        ) == dimension

        print(name, ": LOADED")

        print("Feature Dimension:", dimension)

    print("Portable Classifier Engine: PASSED")