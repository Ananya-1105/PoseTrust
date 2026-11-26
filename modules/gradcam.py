"""Class-specific Grad-CAM for the deployed EfficientNet-B0."""
import cv2
import numpy as np
import torch
from PIL import Image
from threading import RLock
from modules.efficientnet_inference import load_efficientnet, image_transform

_LOCK = RLock()


def explain_face(image, target_class=0):
    if target_class not in (0, 1):
        raise ValueError('Target class must be 0 (fake) or 1 (real).')
    image = image if isinstance(image, Image.Image) else Image.fromarray(image)
    image = image.convert('RGB').resize((128, 128), Image.Resampling.BILINEAR)
    rgb = np.asarray(image)
    with _LOCK, torch.enable_grad():
        model = load_efficientnet()
        model.eval()
        x = image_transform(image).unsqueeze(0).to(next(model.parameters()).device)
        x.requires_grad_(True)
        captured = []
        handle = model.features[-1].register_forward_hook(lambda m, i, o: captured.append(o))
        try:
            logits = model(x)
            activation = captured[-1]
            gradient = torch.autograd.grad(logits[0, target_class], activation)[0]
            weights = gradient.mean(dim=(2, 3), keepdim=True)
            cam = (weights * activation).sum(dim=1).relu()[0].detach().cpu().numpy()
            scores = logits.softmax(dim=1)[0].detach().cpu().numpy()
        finally:
            handle.remove()
    if not np.isfinite(cam).all() or not np.isfinite(scores).all():
        raise ValueError('Non-finite attribution or model output.')
    span = float(cam.max() - cam.min())
    informative = span > 1e-12
    cam = (cam - cam.min()) / span if informative else np.zeros_like(cam)
    cam = cv2.resize(cam, (128, 128), interpolation=cv2.INTER_LINEAR)
    heatmap = cv2.cvtColor(cv2.applyColorMap(np.uint8(np.clip(cam, 0, 1)*255), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    alpha = (0.55 * cam)[..., None]
    overlay = np.uint8(np.clip(rgb * (1-alpha) + heatmap * alpha, 0, 255))
    return {'face': rgb, 'heatmap': heatmap, 'overlay': overlay, 'informative': informative,
            'target_class': target_class, 'fake_score': float(scores[0]), 'real_score': float(scores[1])}


if __name__ == '__main__':
    rng = np.random.default_rng(42)
    face = rng.integers(0, 256, (128, 128, 3), dtype=np.uint8)
    for target in (0, 1):
        result = explain_face(face, target)
        assert result['overlay'].shape == (128, 128, 3)
        assert abs(result['fake_score'] + result['real_score'] - 1) < 1e-5
        print('Target:', target, '| Overlay:', result['overlay'].shape, '| Non-flat map:', result['informative'])
    print('Grad-CAM smoke test: PASSED')
