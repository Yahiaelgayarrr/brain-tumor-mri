"""Grad-CAM library behaviour that the P5 upsampling definition depends on. Tiny random CNN on CPU; no project data or model."""
import numpy as np
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import scale_cam_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torch import nn


class _Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Sequential(nn.Conv2d(3, 8, 7, 8, 3), nn.ReLU())
        self.b = nn.Sequential(nn.Conv2d(8, 8, 3, 4, 1), nn.ReLU())
        self.head = nn.Linear(8, 4)

    def forward(self, x):
        return self.head(self.b(self.a(x)).mean((2, 3)))


class _Capture(GradCAM):
    """Keeps the weighted activation sum (before ReLU) that the library itself computes."""

    def get_cam_image(self, *args, **kwargs):
        cam = super().get_cam_image(*args, **kwargs)
        self.low = np.float32(cam).copy()
        return cam


def test_library_output_is_its_scaling_function_applied_twice():
    """One call (min-max, then resize) is NOT the library's output: it min-maxes once more after the resize."""
    torch.manual_seed(0)
    model, x = _Net().eval(), torch.rand(4, 3, 256, 256)
    with _Capture(model, [model.b]) as cam:
        out = cam(x, [ClassifierOutputTarget(i) for i in range(4)])
    assert cam.low.shape == (4, 8, 8)
    once = scale_cam_image(np.maximum(cam.low, 0), (256, 256))
    assert np.abs(once - out).max() > 1e-5
    np.testing.assert_allclose(scale_cam_image(once), out, atol=1e-6)
