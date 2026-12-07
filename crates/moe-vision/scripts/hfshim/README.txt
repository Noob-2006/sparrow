Minimal stand-ins for Pillow and torchvision so the *real* HF Qwen2VLImageProcessor /
Qwen3VLVideoProcessor code runs in the project venv (which has neither package and must not be
pip-installed into). Only what the processors touch for numpy/torch uint8 inputs is provided.
torchvision.transforms.v2.functional.resize reproduces torchvision's resize_image semantics:
uint8 + BICUBIC on CPU uses torch's native uint8 antialiased kernel (what torchvision >= 0.17
does via _do_native_uint8_resize_on_cpu), float inputs use F.interpolate(antialias=True).
Used only by scripts/hf_reference.py (put this directory first on sys.path).
