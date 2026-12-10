# author: Zhiyuan Yan
# email: zhiyuanyan@link.cuhk.edu.cn
# date: 2023-03-30
# Source frame loading and augmentation adapted from DeepfakeBench.
# Modified for the 18-domain MSFDA protocol to read the source splits, map
# domain-specific real and fake labels, and filter missing frames before sampling.


import json
import os
import random
from copy import deepcopy

import cv2
import lmdb
import numpy as np
import torch
from PIL import Image
from torch.utils import data
from torchvision import transforms as T

from .augmentation import A, IsotropicResize


def _pack_optional(values, stack=False):
    """Keep missing frame annotations as lists until batch collation."""
    if any(item is None or (isinstance(item, list) and None in item) for item in values):
        return None
    return torch.stack(values) if stack else values[0]


class SourceDataset(data.Dataset):
    """Read and augment source frames for training or checkpoint selection."""

    def __init__(self, config, mode="train"):
        self.config = config
        self.mode = mode
        # Validation uses the test frame budget unless configured separately.
        _frame_num_cfg = config.get("frame_num", {})
        self.frame_num = _frame_num_cfg.get(mode, _frame_num_cfg.get("test", 16))

        self.video_level = config.get("video_mode", False)
        self.clip_size = config.get("clip_size", None)
        self.lmdb = config.get("lmdb", False)

        domains = config["train_dataset"] if mode == "train" else [config[f"{mode}_dataset"]]
        image_list, label_list = [], []
        for domain in domains:
            images, labels, _ = self.collect_img_and_label_for_one_dataset(domain)
            image_list.extend(images)
            label_list.extend(labels)
        if self.lmdb:
            if len(domains) != 1:
                raise ValueError("Use one source domain per LMDB")
            db_path = os.path.join(config["lmdb_dir"], f"{domains[0]}_lmdb")
            self.env = lmdb.open(db_path, create=False, subdir=True, readonly=True, lock=False)
        self.image_list, self.label_list = image_list, label_list

        # Create a dictionary containing the image and label lists
        self.data_dict = {
            "image": self.image_list,
            "label": self.label_list,
        }

        self.transform = self.init_data_aug_method()

    def init_data_aug_method(self):
        # Build transform list; conditionally skip IsotropicResize when using
        # landmarks (non-isotropic resize breaks landmark coordinate consistency).
        transform_list = [
            A.HorizontalFlip(p=self.config["data_aug"]["flip_prob"]),
            A.Rotate(
                limit=self.config["data_aug"]["rotate_limit"],
                p=self.config["data_aug"]["rotate_prob"],
            ),
            A.GaussianBlur(
                blur_limit=self.config["data_aug"]["blur_limit"],
                p=self.config["data_aug"]["blur_prob"],
            ),
        ]
        if not self.config["with_landmark"]:
            transform_list.append(
                A.OneOf(
                    [
                        IsotropicResize(
                            max_side=self.config["resolution"],
                            interpolation_down=cv2.INTER_AREA,
                            interpolation_up=cv2.INTER_CUBIC,
                        ),
                        IsotropicResize(
                            max_side=self.config["resolution"],
                            interpolation_down=cv2.INTER_AREA,
                            interpolation_up=cv2.INTER_LINEAR,
                        ),
                        IsotropicResize(
                            max_side=self.config["resolution"],
                            interpolation_down=cv2.INTER_LINEAR,
                            interpolation_up=cv2.INTER_LINEAR,
                        ),
                    ],
                    p=1,
                )
            )
        transform_list += [
            A.OneOf(
                [
                    A.RandomBrightnessContrast(
                        brightness_limit=self.config["data_aug"]["brightness_limit"],
                        contrast_limit=self.config["data_aug"]["contrast_limit"],
                    ),
                    A.FancyPCA(),
                    A.HueSaturationValue(),
                ],
                p=0.5,
            ),
            A.ImageCompression(
                quality_lower=self.config["data_aug"]["quality_lower"],
                quality_upper=self.config["data_aug"]["quality_upper"],
                p=0.5,
            ),
        ]
        trans = A.Compose(
            transform_list,
            keypoint_params=A.KeypointParams(format="xy") if self.config["with_landmark"] else None,
        )
        return trans

    def collect_img_and_label_for_one_dataset(self, dataset_name: str):
        """Sample frames within each video, then shuffle the domain once."""
        label_list = []
        frame_path_list = []

        # Record video name for video-level metrics
        video_name_list = []

        path = os.path.join(self.config["dataset_json_folder"], dataset_name + ".json")
        with open(path, encoding="utf-8") as stream:
            dataset_info = json.load(stream)

        domain = dataset_name.removesuffix("_ff")
        labels = {f"{domain}_Real": 0, f"{domain}_Fake": 1}
        for splits in dataset_info[dataset_name].values():
            sub_dataset_info = splits[self.mode]

            # Iterate over the videos in the dataset
            for video_name, video_info in sub_dataset_info.items():
                # Unique video name
                unique_video_name = video_info["label"] + "_" + video_name

                # Get the label and frame paths for the current video
                label = labels[video_info["label"]]
                frame_paths = video_info["frames"]
                # Filter missing files before computing the stride for this video.
                available = [p for p in frame_paths if os.path.exists(p)]
                if len(available) != len(frame_paths):
                    print(
                        f"{unique_video_name}: skipped {len(frame_paths) - len(available)} missing frames"
                    )
                frame_paths = available
                if len(frame_paths) == 0:
                    print(f"{unique_video_name} has no existing frames. Let's skip it.")
                    continue
                if self.video_level:
                    frame_paths = sorted(
                        frame_paths,
                        key=lambda path: int(
                            os.path.basename(path.replace("\\", "/")).split(".")[0]
                        ),
                    )

                orig_total_frames = len(frame_paths)
                if self.frame_num < orig_total_frames:
                    if self.video_level:
                        # Select clip_size continuous frames from a random start position
                        start_frame = random.randint(0, orig_total_frames - self.frame_num)
                        frame_paths = frame_paths[start_frame : start_frame + self.frame_num]
                    else:
                        # Select self.frame_num frames evenly distributed throughout the video
                        step = orig_total_frames // self.frame_num
                        frame_paths = frame_paths[::step][: self.frame_num]

                if self.video_level:
                    if self.clip_size is None:
                        raise ValueError("clip_size is required in video mode")
                    length = len(frame_paths)
                    count = length // self.clip_size
                    clips = []
                    if count:
                        last_start = length - self.clip_size
                        stride = last_start // (count - 1) if count > 1 else last_start + 1
                        for i in range(count):
                            start = random.randrange(
                                i * stride, min((i + 1) * stride, last_start + 1)
                            )
                            clips.append(frame_paths[start : start + self.clip_size])
                    frame_paths = clips

                frame_path_list.extend(frame_paths)
                label_list.extend([label] * len(frame_paths))
                video_name_list.extend([unique_video_name] * len(frame_paths))

        # Shuffle the label and frame path lists in the same order
        shuffled = list(zip(label_list, frame_path_list, video_name_list))
        random.shuffle(shuffled)
        if not shuffled:
            raise ValueError(f"No readable frames for {dataset_name} in {self.mode}")
        label_list, frame_path_list, video_name_list = zip(*shuffled)

        return frame_path_list, label_list, video_name_list

    def load_rgb(self, file_path, return_original_size=False):
        """
        Load an RGB image from a file path and resize it to a specified resolution.

        Args:
            file_path: A string indicating the path to the image file.
            return_original_size: If True, also return the original (height, width)
                                  before resize. Defaults to False.

        Returns:
            If return_original_size is False:
                An Image object containing the loaded and resized image.
            If return_original_size is True:
                A tuple of (Image, (orig_h, orig_w)).

        Raises:
            ValueError: If the loaded image is None.
        """
        size = self.config["resolution"]
        if not self.lmdb:
            img = cv2.imread(file_path)

            if img is None:
                with Image.open(file_path) as source:
                    img = cv2.cvtColor(np.array(source), cv2.COLOR_RGB2BGR)
        else:
            with self.env.begin(write=False) as txn:
                # transfer the path format from rgb-path to lmdb-key
                if file_path[0] == ".":
                    file_path = file_path.replace("./datasets\\", "")

                image_bin = txn.get(file_path.encode())
                image_buf = np.frombuffer(image_bin, dtype=np.uint8)
                img = cv2.imdecode(image_buf, cv2.IMREAD_COLOR)
        orig_h, orig_w = img.shape[:2]
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_CUBIC)
        result = Image.fromarray(np.array(img, dtype=np.uint8))
        if return_original_size:
            return result, (orig_h, orig_w)
        return result

    def load_mask(self, file_path):
        """
        Load a binary mask image from a file path and resize it to a specified resolution.

        Args:
            file_path: A string indicating the path to the mask file.

        Returns:
            A numpy array containing the loaded and resized mask.

        Raises:
            None.
        """
        size = self.config["resolution"]
        if file_path is None:
            return np.zeros((size, size, 1))
        if not self.lmdb:
            if os.path.exists(file_path):
                mask = cv2.imread(file_path, 0)
                if mask is None:
                    mask = np.zeros((size, size))
            else:
                return np.zeros((size, size, 1))
        else:
            with self.env.begin(write=False) as txn:
                # transfer the path format from rgb-path to lmdb-key
                if file_path[0] == ".":
                    file_path = file_path.replace("./datasets\\", "")
                image_bin = txn.get(file_path.encode())
                image_buf = np.frombuffer(image_bin, dtype=np.uint8)
                # LMDB mask records use the original color decoding mode.
                mask = cv2.imdecode(image_buf, cv2.IMREAD_COLOR)
        mask = cv2.resize(mask, (size, size)) / 255
        mask = np.expand_dims(mask, axis=2)
        return np.float32(mask)

    def load_landmark(self, file_path):
        """
        Load 2D facial landmarks from a file path.

        Args:
            file_path: A string indicating the path to the landmark file.

        Returns:
            A numpy array containing the loaded landmarks.

        Raises:
            None.
        """
        if file_path is None:
            return np.zeros((81, 2))
        if not self.lmdb:
            if os.path.exists(file_path):
                landmark = np.load(file_path)
            else:
                return np.zeros((81, 2))
        else:
            with self.env.begin(write=False) as txn:
                # transfer the path format from rgb-path to lmdb-key
                if file_path[0] == ".":
                    file_path = file_path.replace("./datasets\\", "")
                binary = txn.get(file_path.encode())
                landmark = np.frombuffer(binary, dtype=np.uint32).reshape((81, 2))
        return np.float32(landmark)

    def to_tensor(self, img):
        """
        Convert an image to a PyTorch tensor.
        """
        return T.ToTensor()(img)

    def normalize(self, img):
        """
        Normalize an image.
        """
        mean = self.config["mean"]
        std = self.config["std"]
        normalize = T.Normalize(mean=mean, std=std)
        return normalize(img)

    def data_aug(self, img, landmark=None, mask=None, augmentation_seed=None):
        """
        Apply data augmentation to an image, landmark, and mask.

        Args:
            img: An Image object containing the image to be augmented.
            landmark: A numpy array containing the 2D facial landmarks to be augmented.
            mask: A numpy array containing the binary mask to be augmented.

        Returns:
            The augmented image, landmark, and mask.
        """

        # Set the seed for the random number generator
        if augmentation_seed is not None:
            random.seed(augmentation_seed)
            np.random.seed(augmentation_seed)

        # Create a dictionary of arguments
        kwargs = {"image": img}

        # Check if the landmark and mask are not None
        if landmark is not None:
            # Clip landmarks to valid image range to prevent albumentations ValueError
            # (landmarks may be from original resolution before resize, or have edge rounding errors)
            h, w = img.shape[:2]
            landmark = np.copy(landmark)
            landmark[:, 0] = np.clip(landmark[:, 0], 0, w - 1)
            landmark[:, 1] = np.clip(landmark[:, 1], 0, h - 1)
            kwargs["keypoints"] = landmark
            kwargs["keypoint_params"] = A.KeypointParams(format="xy")
        if mask is not None:
            kwargs["mask"] = mask

        # Apply data augmentation
        transformed = self.transform(**kwargs)

        # Get the augmented image, landmark, and mask
        augmented_img = transformed["image"]
        augmented_landmark = transformed.get("keypoints")
        augmented_mask = transformed.get("mask")

        # Convert the augmented landmark to a numpy array
        if augmented_landmark is not None:
            augmented_landmark = np.array(augmented_landmark)

        # Reset the seeds to ensure different transformations for different videos
        if augmentation_seed is not None:
            random.seed()
            np.random.seed()

        return augmented_img, augmented_landmark, augmented_mask

    def __getitem__(self, index, no_norm=False):
        """
        Returns the data point at the given index.

        Args:
            index (int): The index of the data point.

        Returns:
            A tuple containing the image tensor, the label tensor, the landmark tensor,
            and the mask tensor.
        """
        # Get the image paths and label
        image_paths = self.data_dict["image"][index]
        label = self.data_dict["label"][index]

        if not isinstance(image_paths, list):
            image_paths = [image_paths]  # for the image-level IO, only one frame is used

        image_tensors = []
        landmark_tensors = []
        mask_tensors = []
        augmentation_seed = None

        for image_path in image_paths:
            # Initialize a new seed for data augmentation at the start of each video
            if self.video_level and image_path == image_paths[0]:
                augmentation_seed = random.randint(0, 2**32 - 1)

            # Get the mask and landmark paths
            mask_path = image_path.replace("frames", "masks")  # Use .png for mask
            landmark_path = image_path.replace("frames", "landmarks").replace(
                ".png", ".npy"
            )  # Use .npy for landmark

            # Missing frames were filtered before sampling. Surface decode errors with the original path.
            image, (orig_h, orig_w) = self.load_rgb(image_path, return_original_size=True)
            image = np.array(image)  # Convert to numpy array for data augmentation

            # Load mask and landmark (if needed)
            if self.mode == "train" and self.config["with_mask"]:
                mask = self.load_mask(mask_path)
            else:
                mask = None
            if self.mode == "train" and self.config["with_landmark"]:
                landmarks = self.load_landmark(landmark_path)
            elif self.config["model_name"] == "sbi" and self.config["with_landmark"]:
                try:
                    landmarks = self.load_landmark(landmark_path)
                except (OSError, ValueError):
                    landmarks = None
            else:
                landmarks = None

            # Scale landmarks to match the resized image resolution
            if landmarks is not None:
                scale_x = self.config["resolution"] / orig_w
                scale_y = self.config["resolution"] / orig_h
                landmarks[:, 0] = landmarks[:, 0] * scale_x
                landmarks[:, 1] = landmarks[:, 1] * scale_y

            # Do Data Augmentation
            if self.mode == "train" and self.config["use_data_augmentation"]:
                image_trans, landmarks_trans, mask_trans = self.data_aug(
                    image, landmarks, mask, augmentation_seed
                )
            else:
                image_trans, landmarks_trans, mask_trans = (
                    deepcopy(image),
                    deepcopy(landmarks),
                    deepcopy(mask),
                )

            # To tensor and normalize
            if not no_norm:
                image_trans = self.normalize(self.to_tensor(image_trans))
                if self.mode == "train" and self.config["with_landmark"]:
                    landmarks_trans = torch.from_numpy(landmarks_trans)
                if self.mode == "train" and self.config["with_mask"]:
                    mask_trans = torch.from_numpy(mask_trans)

            image_tensors.append(image_trans)
            landmark_tensors.append(landmarks_trans)
            mask_tensors.append(mask_trans)

        images = torch.stack(image_tensors) if self.video_level else image_tensors[0]
        landmarks = _pack_optional(landmark_tensors, self.video_level)
        masks = _pack_optional(mask_tensors, self.video_level)
        # Keep per-frame lists when optional annotations are absent.
        return (
            images,
            label,
            landmark_tensors if landmarks is None else landmarks,
            mask_tensors if masks is None else masks,
        )

    @staticmethod
    def collate_fn(batch):
        images, labels, landmarks, masks = zip(*batch)
        return {
            "image": torch.stack(images),
            "label": torch.LongTensor(labels),
            "landmark": _pack_optional(landmarks, stack=True),
            "mask": _pack_optional(masks, stack=True),
        }

    def __len__(self):
        return len(self.image_list)
