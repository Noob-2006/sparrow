"""Shim: just enough of PIL.Image for transformers' import-time references."""
import enum


class Resampling(enum.IntEnum):
    NEAREST = 0
    LANCZOS = 1
    BILINEAR = 2
    BICUBIC = 3
    BOX = 4
    HAMMING = 5


NEAREST = Resampling.NEAREST
BILINEAR = Resampling.BILINEAR
BICUBIC = Resampling.BICUBIC
LANCZOS = Resampling.LANCZOS


class Image:  # never instantiated: inputs are numpy / torch
    pass


def open(*a, **k):
    raise NotImplementedError("PIL shim: decoding is not supported")


def fromarray(*a, **k):
    raise NotImplementedError("PIL shim: fromarray is not supported")
