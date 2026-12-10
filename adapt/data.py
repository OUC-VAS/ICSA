"""Target frame dataset, fixed/weak/strong views and cycle data loaders."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

from train_source.augmentation import A, IsotropicResize


JSON_ROOT = Path("protocols_json/within_category")
# Generated faces can share a numeric video ID with real faces in these domains.
GENERATED_FACE_DOMAINS = {"DiT", "rddm", "StyleGANXL", "VQGAN", "StyleGAN3", "ddim"}
FRAME_COLUMNS = [
    "sample_index",
    "image_path",
    "face_path",
    "label",
    "video_id",
    "frame_idx",
    "domain_name",
]


def dataset_reference(domain: str, split: str) -> str:
    directory = JSON_ROOT / "target" if split == "target" else JSON_ROOT / "source"
    return f"{directory}/{domain}_ff.json#{split}"


def parse_manifest_reference(reference: str | Path) -> tuple[Path, str | None]:
    filename, separator, split = str(reference).rpartition("#")
    if not separator:
        filename, split = str(reference), None
    path = Path(filename)
    if path.suffix.lower() == ".json":
        if split not in {"train", "val", "test", "target"}:
            raise ValueError(
                f"JSON input must explicitly select #train/#val/#test/#target: {reference}"
            )
    elif path.suffix.lower() != ".csv" or split is not None:
        raise ValueError(f"Unsupported dataset reference: {reference}")
    return path, split


def json_frame_records(definition: dict, split: str) -> list[dict]:
    """Expand one JSON split into deterministic per-frame records."""
    records = []
    for domain_name, categories in definition.items():
        domain = domain_name.removesuffix("_ff")
        for label_name, splits in categories.items():
            if split not in splits:
                raise ValueError(f"{domain_name}/{label_name} has no {split!r} split")
            label = int("fake" in label_name.lower())
            for video_key, info in splits[split].items():
                # Prefix generated-face fake video IDs so they do not collide with real video IDs.
                video_id = (
                    f"{domain}_{video_key}"
                    if label and domain in GENERATED_FACE_DOMAINS
                    else video_key
                )
                for frame_idx, image_path in enumerate(info["frames"]):
                    records.append(
                        dict(
                            image_path=image_path,
                            face_path=float("nan"),
                            label=label,
                            video_id=video_id,
                            frame_idx=frame_idx,
                            domain_name=domain_name,
                        )
                    )
    records.sort(key=lambda row: (row["video_id"], row["frame_idx"]))
    for index, row in enumerate(records):
        row["sample_index"] = index
    return records


def load_manifest_df(reference: str | Path) -> pd.DataFrame:
    path, split = parse_manifest_reference(reference)
    if split is None:
        return pd.read_csv(path)
    definition = json.loads(path.read_text(encoding="utf-8"))
    return pd.DataFrame(json_frame_records(definition, split), columns=FRAME_COLUMNS)


class Compose:
    """Chain multiple transforms sequentially."""

    def __init__(self, transforms: Sequence):
        self.transforms = list(transforms)

    def __call__(self, img):
        for t in self.transforms:
            img = t(img)
        return img


class Resize:
    """Resize image to target size using bilinear interpolation."""

    def __init__(self, size: Tuple[int, int]):
        self.size = size

    def __call__(self, img: Image.Image) -> Image.Image:
        return img.resize(self.size, Image.BILINEAR)


class RandomHorizontalFlip:
    """Randomly horizontally flip image with probability p."""

    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        return ImageOps.mirror(img) if random.random() < self.p else img


class ToTensor:
    """Convert PIL Image to PyTorch tensor in [0, 1] range, (C, H, W) layout."""

    def __call__(self, img: Image.Image) -> torch.Tensor:
        arr = np.asarray(img, dtype=np.float32) / 255.0
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        arr = arr.transpose(2, 0, 1)  # (H, W, C) → (C, H, W)
        return torch.from_numpy(arr)


class Normalize:
    """Normalize tensor: (x - mean) / std."""

    def __init__(self, mean: List[float], std: List[float]):
        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std


class AlbumentationsStrongTransform:
    """Apply the source Albumentations pipeline to a resized RGB image.

    Return the normalized tensor used as the strong student view.
    """

    def __init__(
        self, image_size: int, mean: Optional[List[float]] = None, std: Optional[List[float]] = None
    ):
        self.image_size = image_size
        mean = mean or _MEAN
        std = std or _STD
        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
        self.aug = A.Compose(
            [
                A.HorizontalFlip(p=0.5),
                A.Rotate(
                    limit=[-10, 10], p=0.0
                ),  # Preserve the original transform sequence for seeded runs.
                A.GaussianBlur(blur_limit=[3, 7], p=0.5),
                # Sample from the three interpolation pairs used in source training.
                A.OneOf(
                    [
                        IsotropicResize(
                            max_side=image_size,
                            interpolation_down=cv2.INTER_AREA,
                            interpolation_up=cv2.INTER_CUBIC,
                        ),
                        IsotropicResize(
                            max_side=image_size,
                            interpolation_down=cv2.INTER_AREA,
                            interpolation_up=cv2.INTER_LINEAR,
                        ),
                        IsotropicResize(
                            max_side=image_size,
                            interpolation_down=cv2.INTER_LINEAR,
                            interpolation_up=cv2.INTER_LINEAR,
                        ),
                    ],
                    p=1,
                ),
                A.OneOf(
                    [
                        A.RandomBrightnessContrast(
                            brightness_limit=[-0.1, 0.1], contrast_limit=[-0.1, 0.1]
                        ),
                        A.FancyPCA(),
                        A.HueSaturationValue(),
                    ],
                    p=0.5,
                ),
                A.ImageCompression(quality_lower=40, quality_upper=100, p=0.5),
            ]
        )

    def __call__(self, img: Image.Image) -> torch.Tensor:
        img = img.resize((self.image_size, self.image_size), Image.BILINEAR)
        arr = np.array(img)
        out = self.aug(image=arr)["image"]
        tensor = torch.from_numpy(out).permute(2, 0, 1).float() / 255.0
        return (tensor - self.mean) / self.std


# Preset transform builders

_MEAN = [0.5, 0.5, 0.5]
_STD = [0.5, 0.5, 0.5]


def build_eval_transform(
    image_size: int,
    mean: Optional[List[float]] = None,
    std: Optional[List[float]] = None,
) -> Compose:
    """Eval transform: no randomness, deterministic output."""
    return Compose(
        [
            Resize((image_size, image_size)),
            ToTensor(),
            Normalize(mean or _MEAN, std or _STD),
        ]
    )


def build_weak_transform(
    image_size: int,
    mean: Optional[List[float]] = None,
    std: Optional[List[float]] = None,
) -> Compose:
    """Weak augment: resize + random flip only. Used for teacher input."""
    return Compose(
        [
            Resize((image_size, image_size)),
            RandomHorizontalFlip(0.5),
            ToTensor(),
            Normalize(mean or _MEAN, std or _STD),
        ]
    )


def build_strong_transform(
    image_size: int,
    mean: Optional[List[float]] = None,
    std: Optional[List[float]] = None,
):
    """Build the strong input view for student training."""
    return AlbumentationsStrongTransform(image_size, mean=mean, std=std)


class FaceCropMissingError(RuntimeError):
    """Raised when a face crop is required but not available."""

    pass


def _uniform_subsample_per_video(df: pd.DataFrame, frame_num: int) -> pd.DataFrame:
    """Uniformly subsample `frame_num` frames per video_id (take all if fewer).

    Use the same integer stride as the source dataset to preserve frame order.
    Renumbers `sample_index` (0..N-1) so the prior cache key matches the
    subsampled FrameDataset __len__/__getitem__ exactly.
    """
    out = []
    for _, grp in df.groupby("video_id", sort=False):
        grp = grp.sort_values("frame_idx")
        n = len(grp)
        if n <= frame_num:
            out.append(grp)
        else:
            step = n // frame_num
            picked = [grp.iloc[i] for i in range(0, n, step)][:frame_num]
            out.append(pd.concat(picked, axis=1).T)
    if not out:
        return df
    sampled = pd.concat(out, ignore_index=True)
    sampled["sample_index"] = range(len(sampled))
    return sampled


class FrameDataset(Dataset):
    """
    Frame-level dataset loaded from a JSON split or CSV manifest.

    Frame columns: sample_index, image_path, face_path(optional), label,
                 video_id, frame_idx, domain_name(optional), pair_id(optional).

    Modes (determined by return_weak_strong):
      - Source / eval mode:  returns {'image': Tensor, 'label': int, 'meta': {...}}
      - Target adaptation:   returns {'image_w': Tensor, 'image_s': Tensor, 'label': int, 'meta': {...}}
    """

    def __init__(
        self,
        manifest_csv: str | Path,
        transform=None,
        weak_transform=None,
        strong_transform=None,
        return_weak_strong: bool = False,
        use_face_crop: bool = True,
        strict_face_only: bool = False,
        frame_num: int = 0,
        include_labels: bool = True,
    ):
        self.df = load_manifest_df(manifest_csv)
        if frame_num and frame_num > 0:
            self.df = _uniform_subsample_per_video(self.df, frame_num)
        self.transform = transform
        self.weak_transform = weak_transform
        self.strong_transform = strong_transform
        self.return_weak_strong = return_weak_strong
        self.use_face_crop = use_face_crop
        self.strict_face_only = strict_face_only
        self.include_labels = include_labels

    def __len__(self) -> int:
        return len(self.df)

    def _pick_path(self, row) -> str:
        """Select image path: prefer face_path if available, fallback to image_path."""
        face_path = row.get("face_path") if "face_path" in self.df.columns else None
        if self.use_face_crop and isinstance(face_path, str) and face_path:
            p = Path(face_path)
            if p.exists():
                return str(p)
            if self.strict_face_only:
                raise FaceCropMissingError(f"Face crop missing: {face_path}")
        elif self.strict_face_only and self.use_face_crop:
            raise FaceCropMissingError(
                "strict_face_only=True but face_path column missing or empty."
            )
        return str(row["image_path"])

    def __getitem__(self, idx: int) -> Dict:
        row = self.df.iloc[idx]
        img = Image.open(self._pick_path(row)).convert("RGB")

        meta = {
            "sample_index": int(row["sample_index"]),
            "video_id": str(row.get("video_id", "")),
            "frame_idx": int(row.get("frame_idx", 0)),
            "domain_name": str(row.get("domain_name", "generic")),
            "pair_id": str(row.get("pair_id", "")),
        }
        label_fields = {"label": int(row["label"])} if self.include_labels else {}

        if self.return_weak_strong:
            return {
                "image_w": self.weak_transform(img),
                "image_s": self.strong_transform(img),
                **label_fields,
                "meta": meta,
            }
        return {"image": self.transform(img), **label_fields, "meta": meta}


class CycleFrameDataset(FrameDataset):
    """Generate three unlabeled views from the same sampled RGB frame."""

    def __init__(self, fixed_dataset, image_size, mean=None, std=None):
        self.df = fixed_dataset.df
        self.transform = fixed_dataset.transform
        self.use_face_crop = fixed_dataset.use_face_crop
        self.strict_face_only = fixed_dataset.strict_face_only
        self.weak_transform = build_weak_transform(image_size, mean=mean, std=std)
        self.strong_transform = build_strong_transform(image_size, mean=mean, std=std)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        with Image.open(self._pick_path(row)) as source:
            image = source.convert("RGB")
        return {
            "image_0": self.transform(image),
            "image_w": self.weak_transform(image),
            "image_s": self.strong_transform(image),
            "meta": {"sample_index": int(row["sample_index"])},
        }


def cycle_worker_seed(worker_id):
    # Seed Python and NumPy augmentations from the worker's PyTorch seed.
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def build_cycle_dataset(fixed_dataset, image_size=256, mean=None, std=None):
    return CycleFrameDataset(fixed_dataset, image_size, mean=mean, std=std)


def build_cycle_loader(dataset, batch_size, num_workers, seed):
    """Shuffle with an independent generator and include the last partial batch."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        generator=torch.Generator().manual_seed(seed),
        worker_init_fn=cycle_worker_seed,
    )


# DataLoader builders


def _build_loader(
    ds: Dataset,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    distributed: bool,
) -> DataLoader:
    sampler = DistributedSampler(ds, shuffle=shuffle) if distributed else None
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=(shuffle and sampler is None),
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=shuffle,
    )


def build_eval_loader(
    manifest_csv: str,
    batch_size: int,
    image_size: int,
    num_workers: int,
    use_face_crop: bool = True,
    strict_face_only: bool = False,
    distributed: bool = False,
    frame_num: int = 0,
    mean: Optional[List[float]] = None,
    std: Optional[List[float]] = None,
) -> DataLoader:
    """Build DataLoader for evaluation (eval transform, not shuffled)."""
    ds = FrameDataset(
        manifest_csv,
        transform=build_eval_transform(image_size, mean=mean, std=std),
        use_face_crop=use_face_crop,
        strict_face_only=strict_face_only,
        frame_num=frame_num,
    )
    return _build_loader(ds, batch_size, num_workers, shuffle=False, distributed=distributed)
