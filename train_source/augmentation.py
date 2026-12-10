"""Import the pinned augmentation libraries without editing site-packages.

imgaug 0.4.0 reads three np.sctypes groups during import. NumPy 2 removed
that attribute. The temporary lookup below provides those dtype groups only
for the duration of the import, and removes it immediately afterward before
any augmentation or training takes place.

This handles that import incompatibility only; it is not a general NumPy 2
port of every optional imgaug augmenter.
"""

from __future__ import annotations

from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from threading import RLock
from types import ModuleType

import cv2
import numpy as np

COMPATIBILITY_ID = "imgaug-0.4.0-numpy2-dtypes-v1"
_IMPORT_LOCK = RLock()


def _dtype_groups() -> dict[str, list[type]]:
    floats = [np.float16, np.float32, np.float64]
    if hasattr(np, "longdouble"):
        floats.append(np.longdouble)
    return {
        "float": floats,
        "int": [np.int8, np.int16, np.int32, np.int64],
        "uint": [np.uint8, np.uint16, np.uint32, np.uint64],
    }


def _import_augmentation_library(name: str) -> ModuleType:
    with _IMPORT_LOCK:
        bridge = None
        if "sctypes" not in np.__dict__:
            try:
                needs_bridge = version("imgaug") == "0.4.0"
            except PackageNotFoundError:
                needs_bridge = False
            if needs_bridge:
                bridge = _dtype_groups()
                np.sctypes = bridge
        try:
            return import_module(name)
        finally:
            if bridge is not None and np.__dict__.get("sctypes") is bridge:
                del np.sctypes


def import_albumentations() -> ModuleType:
    """Load Albumentations and its optional imgaug import with dtype compatibility."""
    return _import_augmentation_library("albumentations")


def import_imgaug() -> ModuleType:
    """Load imgaug with the same scoped NumPy compatibility bridge."""
    return _import_augmentation_library("imgaug")


A = import_albumentations()


def isotropically_resize_image(
    img, size, interpolation_down=cv2.INTER_AREA, interpolation_up=cv2.INTER_CUBIC
):
    h, w = img.shape[:2]
    if max(w, h) == size:
        return img
    if w > h:
        scale = size / w
        h = h * scale
        w = size
    else:
        scale = size / h
        w = w * scale
        h = size
    interpolation = interpolation_up if scale > 1 else interpolation_down
    resized = cv2.resize(img, (int(w), int(h)), interpolation=interpolation)
    return resized


class IsotropicResize(A.DualTransform):
    def __init__(
        self,
        max_side,
        interpolation_down=cv2.INTER_AREA,
        interpolation_up=cv2.INTER_CUBIC,
        always_apply=False,
        p=1,
    ):
        super(IsotropicResize, self).__init__(always_apply, p)
        self.max_side = max_side
        self.interpolation_down = interpolation_down
        self.interpolation_up = interpolation_up

    def apply(
        self, img, interpolation_down=cv2.INTER_AREA, interpolation_up=cv2.INTER_CUBIC, **params
    ):
        return isotropically_resize_image(
            img,
            size=self.max_side,
            interpolation_down=interpolation_down,
            interpolation_up=interpolation_up,
        )

    def apply_to_mask(self, img, **params):
        return self.apply(
            img, interpolation_down=cv2.INTER_NEAREST, interpolation_up=cv2.INTER_NEAREST, **params
        )

    def get_transform_init_args_names(self):
        return ("max_side", "interpolation_down", "interpolation_up")
