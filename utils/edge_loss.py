import torch
import torch.nn.functional as F


def _rgb_to_luminance(image):
    if image.shape[0] == 1:
        return image
    weights = image.new_tensor([0.299, 0.587, 0.114]).view(3, 1, 1)
    return (image[:3] * weights).sum(dim=0, keepdim=True)


def sobel_edge_weight(target, percentile=0.9, eps=1e-6):
    """Return a normalized GT-gradient weight map for edge-focused losses."""
    luminance = _rgb_to_luminance(target.detach()).unsqueeze(0)
    sobel_x = target.new_tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]
    ).view(1, 1, 3, 3)
    sobel_y = target.new_tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]
    ).view(1, 1, 3, 3)
    grad_x = F.conv2d(luminance, sobel_x, padding=1)
    grad_y = F.conv2d(luminance, sobel_y, padding=1)
    magnitude = torch.sqrt(grad_x.square() + grad_y.square() + eps).squeeze(0)

    percentile = float(percentile)
    percentile = min(max(percentile, 0.0), 1.0)
    cutoff = torch.quantile(magnitude.flatten(), percentile).clamp_min(eps)
    return (magnitude / cutoff).clamp(0.0, 1.0)


def edge_aware_l1_loss(prediction, target, percentile=0.9):
    weight = sobel_edge_weight(target, percentile=percentile)
    return (torch.abs(prediction - target) * weight).mean()
