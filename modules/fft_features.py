"""
PoseTrust - Frequency Domain Feature Extraction
FFT_312_v1
"""

import numpy as np

from PIL import Image

from scipy.fft import (
    fft2,
    fftshift,
    fftfreq
)

from modules.model_registry import load_config


# -------------------------------------------------
# Recover frequency feature configuration
# -------------------------------------------------

CONFIG = load_config("fft")

HEIGHT = 128
WIDTH = 128

EPSILON = 1e-12

NUM_RADIAL_BINS = 32
NUM_ANGULAR_BINS = 12

POOLED_GRID_SIZE = 16

BAND_EDGES = np.array(
    [0.0, 0.1, 0.25, 0.5, 1.0]
)


# -------------------------------------------------
# Precomputed frequency coordinate system
# -------------------------------------------------

HANN_WINDOW = np.outer(

    np.hanning(HEIGHT),

    np.hanning(WIDTH)

).astype(np.float32)


fy = fftshift(fftfreq(HEIGHT))
fx = fftshift(fftfreq(WIDTH))

FX, FY = np.meshgrid(fx, fy)

RADIUS = np.sqrt(FX**2 + FY**2)

RADIUS_NORMALIZED = RADIUS / RADIUS.max()

ANGLE = np.mod(
    np.arctan2(FY, FX),
    np.pi
)

RADIAL_INDICES = np.clip(

    (RADIUS_NORMALIZED * NUM_RADIAL_BINS)
    .astype(int),

    0,

    NUM_RADIAL_BINS - 1

).ravel()

ANGULAR_INDICES = np.clip(

    (ANGLE / np.pi * NUM_ANGULAR_BINS)
    .astype(int),

    0,

    NUM_ANGULAR_BINS - 1

).ravel()

BAND_INDICES = np.clip(

    np.digitize(
        RADIUS_NORMALIZED,
        BAND_EDGES
    ) - 1,

    0,

    3

).ravel()

RADIAL_BIN_CENTERS = (

    np.arange(NUM_RADIAL_BINS) + 0.5

) / NUM_RADIAL_BINS

RADIUS_FLAT = RADIUS_NORMALIZED.ravel()

DC_INDEX = (

    (HEIGHT // 2) * WIDTH

    + WIDTH // 2

)


# -------------------------------------------------
# Native-resolution image recovery
# -------------------------------------------------

def prepare_fft_image(image):

    if not isinstance(image, Image.Image):

        image = Image.open(image)

    image = image.convert("RGB")

    if image.size != (WIDTH, HEIGHT):

        image = image.resize(

            (WIDTH, HEIGHT),

            Image.Resampling.BILINEAR

        )

    return np.asarray(

        image,

        dtype=np.float32

    ) / 255.0


# -------------------------------------------------
# FFT spectrum construction
# -------------------------------------------------

def compute_fft_spectrum(image):

    rgb = prepare_fft_image(image)

    gray = (

        0.299 * rgb[:, :, 0]

        + 0.587 * rgb[:, :, 1]

        + 0.114 * rgb[:, :, 2]

    ).astype(np.float32)

    processed = gray - gray.mean()

    processed = processed * HANN_WINDOW

    spectrum = fftshift(
        fft2(processed)
    )

    magnitude = np.abs(spectrum)

    power = magnitude.astype(
        np.float64
    ) ** 2

    power[
        HEIGHT // 2,
        WIDTH // 2
    ] = 0

    total_energy = float(power.sum())

    if total_energy > EPSILON:

        normalized_power = (
            power / total_energy
        )

    else:

        normalized_power = np.zeros_like(
            power
        )

    return {

        "gray": gray,

        "processed_image": processed,

        "magnitude": magnitude,

        "log_magnitude": np.log1p(magnitude),

        "normalized_power": normalized_power,

        "total_spectral_energy": total_energy

    }


# -------------------------------------------------
# Global frequency statistics
# -------------------------------------------------

def global_spectral_features(
    power,
    total_energy,
    radial_energy
):

    if total_energy <= EPSILON:

        return np.zeros(
            8,
            dtype=np.float32
        )

    flat = power.ravel()

    non_dc = np.delete(flat, DC_INDEX)

    positive = non_dc[non_dc > 0]

    entropy = (

        -np.sum(
            positive * np.log(positive)
        )

        / np.log(len(non_dc))

    )

    centroid = np.sum(
        flat * RADIUS_FLAT
    )

    bandwidth = np.sqrt(

        np.sum(

            flat

            * (RADIUS_FLAT - centroid) ** 2

        )

    )

    cumulative = np.cumsum(radial_energy)

    index85 = min(

        np.searchsorted(cumulative, 0.85),

        NUM_RADIAL_BINS - 1

    )

    index95 = min(

        np.searchsorted(cumulative, 0.95),

        NUM_RADIAL_BINS - 1

    )

    rolloff85 = RADIAL_BIN_CENTERS[index85]

    rolloff95 = RADIAL_BIN_CENTERS[index95]

    flatness = (

        np.exp(

            np.mean(
                np.log(non_dc + EPSILON)
            )

        )

        / (non_dc.mean() + EPSILON)

    )

    peak_energy_fraction = flat.max()

    return np.array([

        np.log1p(total_energy),

        entropy,

        centroid,

        bandwidth,

        rolloff85,

        rolloff95,

        flatness,

        peak_energy_fraction

    ], dtype=np.float32)


# -------------------------------------------------
# Construct complete FFT descriptor
# -------------------------------------------------

def extract_fft_features(
    image,
    return_spectrum=False
):

    spectrum = compute_fft_spectrum(image)

    power = spectrum["normalized_power"]

    flat = power.ravel()

    radial = np.bincount(

        RADIAL_INDICES,

        weights=flat,

        minlength=NUM_RADIAL_BINS

    )

    angular = np.bincount(

        ANGULAR_INDICES,

        weights=flat,

        minlength=NUM_ANGULAR_BINS

    )

    bands = np.bincount(

        BAND_INDICES,

        weights=flat,

        minlength=4

    )

    global_features = global_spectral_features(

        power,

        spectrum["total_spectral_energy"],

        radial

    )

    pooled = np.log1p(

        power * HEIGHT * WIDTH

    ).reshape(

        16, 8, 16, 8

    ).mean(

        axis=(1, 3)

    ).ravel()

    features = np.concatenate([

        radial,

        angular,

        bands,

        global_features,

        pooled

    ]).astype(np.float32)

    assert features.shape == (312,)

    assert np.isfinite(features).all()

    if return_spectrum:

        return features, spectrum

    return features


if __name__ == "__main__":

    rng = np.random.default_rng(42)

    image = Image.fromarray(

        rng.integers(

            0, 256,

            size=(128, 128, 3),

            dtype=np.uint8

        )

    )

    features, spectrum = extract_fft_features(

        image,

        return_spectrum=True

    )

    print("FFT Descriptor Shape:", features.shape)

    print("Feature Type:", features.dtype)

    print(

        "Normalized Power Sum:",

        spectrum["normalized_power"].sum()

    )

    print("FFT Feature Extraction: PASSED")