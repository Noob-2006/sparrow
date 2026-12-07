"""Shim of torchvision.transforms.v2.functional (the subset HF image/video processors use)."""
import enum

import torch
import torch.nn.functional as F


class InterpolationMode(enum.Enum):
    NEAREST = "nearest"
    NEAREST_EXACT = "nearest-exact"
    BILINEAR = "bilinear"
    BICUBIC = "bicubic"
    BOX = "box"
    HAMMING = "hamming"
    LANCZOS = "lanczos"


def _native_uint8(interp):
    if interp == InterpolationMode.BILINEAR:
        return "AVX2" in torch.backends.cpu.get_cpu_capability()
    return interp == InterpolationMode.BICUBIC


def resize(image, size, interpolation=InterpolationMode.BILINEAR, max_size=None, antialias=True):
    """torchvision.transforms.v2.functional.resize_image for tensors (explicit [h, w] size)."""
    assert isinstance(size, (list, tuple)) and len(size) == 2, size
    if interpolation in (InterpolationMode.BILINEAR, InterpolationMode.BICUBIC):
        align_corners = False
    else:
        align_corners = None
        antialias = False
    shape = image.shape
    c, oh, ow = shape[-3:]
    nh, nw = int(size[0]), int(size[1])
    if (nh, nw) == (oh, ow):
        return image
    dtype = image.dtype
    acceptable = [torch.float32, torch.float64]
    if interpolation in (InterpolationMode.NEAREST, InterpolationMode.NEAREST_EXACT):
        acceptable.append(torch.uint8)
    elif image.device.type == "cpu" and _native_uint8(interpolation):
        acceptable.append(torch.uint8)
    image = image.reshape(-1, c, oh, ow)
    need_cast = dtype not in acceptable
    if need_cast:
        image = image.to(torch.float32)
    image = F.interpolate(image, size=[nh, nw], mode=interpolation.value, align_corners=align_corners, antialias=antialias)
    if need_cast:
        if interpolation == InterpolationMode.BICUBIC and dtype == torch.uint8:
            image = image.clamp_(min=0, max=255)
        if dtype in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
            image = image.round_()
        image = image.to(dtype=dtype)
    return image.reshape(shape[:-3] + image.shape[-3:])


def normalize(image, mean, std, inplace=False):
    if not image.is_floating_point():
        raise TypeError("normalize expects a float tensor")
    if not inplace:
        image = image.clone()
    dtype, device = image.dtype, image.device
    mean = torch.as_tensor(mean, dtype=dtype, device=device)
    std = torch.as_tensor(std, dtype=dtype, device=device)
    if mean.ndim == 1:
        mean = mean.view(-1, 1, 1)
    if std.ndim == 1:
        std = std.view(-1, 1, 1)
    return image.sub_(mean).div_(std)


def grayscale_to_rgb(image):
    if image.shape[-3] >= 3:
        return image
    return image.expand(image.shape[:-3] + (3,) + image.shape[-2:]).clone()


def to_dtype(image, dtype=torch.float32, scale=False):
    if not scale or image.dtype == dtype:
        return image.to(dtype)
    if image.is_floating_point() and not torch.empty((), dtype=dtype).is_floating_point():
        return image.mul(255).round_().clamp_(0, 255).to(dtype)
    if not image.is_floating_point() and torch.empty((), dtype=dtype).is_floating_point():
        return image.to(dtype).div_(255)
    return image.to(dtype)


def pil_to_tensor(pic):
    raise NotImplementedError("torchvision shim")


def to_tensor(pic):
    raise NotImplementedError("torchvision shim")


def pad(*a, **k):
    raise NotImplementedError("torchvision shim: pad")


def crop(*a, **k):
    raise NotImplementedError("torchvision shim: crop")
