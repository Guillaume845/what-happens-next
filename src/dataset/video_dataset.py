"""
VideoFrameDataset: loads a fixed number of RGB frames per video folder.

Expected layout under root_dir::

    root_dir/
      000_SomeClassName/
        video_12345/
          frame_000.jpg
          frame_001.jpg
          ...
      001_AnotherClass/
        ...

Class index is parsed from the leading number in the class folder name (000, 001, ...).
Each __getitem__ returns:
    video_tensor: float tensor of shape (T, C, H, W)
    label: int64 scalar class index
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset


def _list_frame_paths(video_dir: Path) -> List[Path]:
    """All image files in a video folder, sorted by name."""
    paths: List[Path] = []
    for extension in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
        paths.extend(sorted(video_dir.glob(extension)))
    return sorted(paths, key=lambda p: p.name)


def _parse_class_index(class_dir_name: str) -> Optional[int]:
    """
    Expect folder names like '017_Class_name'. Returns 17, or None if no prefix.
    """
    match = re.match(r"^(\d+)_", class_dir_name)
    if match is None:
        return None
    return int(match.group(1))


def _load_labels_csv(csv_path: Path) -> Dict[str, int]:
    """Read a `video_name,class_idx` CSV into a dict (last value wins on duplicates)."""
    labels: Dict[str, int] = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or "video_name" not in reader.fieldnames or "class_idx" not in reader.fieldnames:
            raise ValueError(f"{csv_path} must have columns 'video_name,class_idx'.")
        for row in reader:
            labels[row["video_name"].strip()] = int(row["class_idx"])
    return labels


def collect_video_samples(
    root_dir: Path,
    labels_csv: Optional[Path] = None,
) -> List[Tuple[Path, int]]:
    """
    Walk root_dir and return list of (video_folder_path, class_index).

    If ``labels_csv`` is given, it is the source of truth for labels: for each
    video folder, the class index is looked up by ``video_dir.name`` in the CSV.
    Videos absent from the CSV are skipped, and duplicates (same video_name in
    multiple class folders on disk) are kept only once. This bypasses the
    numeric folder-name prefix entirely.

    Otherwise, the legacy behavior parses the ``NNN_`` prefix of each class
    folder name as the label.
    """
    root_dir = root_dir.resolve()
    if not root_dir.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {root_dir}")

    samples: List[Tuple[Path, int]] = []
    class_dirs = [p for p in sorted(root_dir.iterdir()) if p.is_dir()]

    if labels_csv is not None:
        labels = _load_labels_csv(Path(labels_csv))
        seen: set = set()
        for class_dir in class_dirs:
            for video_dir in sorted(class_dir.iterdir()):
                if not video_dir.is_dir():
                    continue
                video_name = video_dir.name
                if video_name in seen:
                    continue
                if video_name not in labels:
                    continue
                if len(_list_frame_paths(video_dir)) == 0:
                    continue
                samples.append((video_dir, labels[video_name]))
                seen.add(video_name)
    else:
        # Legacy: parse class index from folder prefix (000_xxx → 0).
        fallback_index = {p.name: i for i, p in enumerate(class_dirs)}
        for class_dir in class_dirs:
            parsed = _parse_class_index(class_dir.name)
            class_index = parsed if parsed is not None else fallback_index[class_dir.name]
            for video_dir in sorted(class_dir.iterdir()):
                if not video_dir.is_dir():
                    continue
                if len(_list_frame_paths(video_dir)) == 0:
                    continue
                samples.append((video_dir, class_index))

    if len(samples) == 0:
        raise RuntimeError(f"No video folders with frames under {root_dir}")

    return samples


def _pick_frame_indices(
    num_available: int,
    num_frames: int,
    sampling: str = "linspace",
    tail_gamma: float = 2.0,
) -> List[int]:
    """
    Indices in [0, num_available - 1], inclusive.
    If fewer frames than requested, indices repeat.

    sampling:
        "linspace"      -> uniform spacing (default).
        "tail_weighted" -> concentrate samples near the end of the clip,
                           matching the anticipation prior that later frames
                           carry more signal. Curve: 1 - (1 - u)^gamma.
    """
    if num_available <= 0:
        raise ValueError("Video has no frames.")
    if num_frames <= 0:
        raise ValueError("num_frames must be positive.")

    if num_available == 1:
        return [0] * num_frames

    u = torch.linspace(0.0, 1.0, steps=num_frames)
    if sampling == "linspace":
        positions = u * (num_available - 1)
    elif sampling == "tail_weighted":
        curve = 1.0 - (1.0 - u) ** float(tail_gamma)
        positions = curve * (num_available - 1)
    else:
        raise ValueError(f"Unknown sampling: {sampling}")
    indices = [int(round(float(x))) for x in positions]
    return indices


class VideoFrameDataset(Dataset):
    def __init__(
        self,
        root_dir: str | Path,
        num_frames: int,
        transform: Callable[[Image.Image], torch.Tensor],
        sample_list: Optional[List[Tuple[Path, int]]] = None,
        sampling: str = "linspace",
        tail_gamma: float = 2.0,
        flip_pair: Optional[Tuple[int, int]] = None,
        flip_pair_prob: float = 0.5,
    ) -> None:
        """
        Args:
            root_dir: Split root (contains class folders).
            num_frames: T in the returned tensor (T, C, H, W).
            transform: Applied independently to each PIL image (typically Resize + ToTensor + Normalize).
            sample_list: Optional pre-built list of (video_dir, label). Use for train/val splits.
        """
        self.root_dir = Path(root_dir)
        self.num_frames = num_frames
        self.transform = transform
        self.sampling = sampling
        self.tail_gamma = tail_gamma
        self.flip_pair_prob = float(flip_pair_prob)
        if flip_pair is None:
            self.flip_pair_map: Dict[int, int] = {}
        else:
            a, b = int(flip_pair[0]), int(flip_pair[1])
            self.flip_pair_map = {a: b, b: a}

        if sample_list is None:
            self.samples = collect_video_samples(self.root_dir)
        else:
            self.samples = list(sample_list)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        video_dir, label = self.samples[index]
        frame_paths = _list_frame_paths(video_dir)
        indices = _pick_frame_indices(
            len(frame_paths), self.num_frames,
            sampling=self.sampling, tail_gamma=self.tail_gamma,
        )

        frames: List[torch.Tensor] = []
        for frame_index in indices:
            path = frame_paths[frame_index]
            with Image.open(path) as image:
                rgb_image = image.convert("RGB")
            # transform: PIL -> (C, H, W)
            tensor_chw = self.transform(rgb_image)
            frames.append(tensor_chw)

        # Stack time dimension: (T, C, H, W)
        video_tensor = torch.stack(frames, dim=0)
        label_int = int(label)

        # Direction-symmetric pair augmentation: horizontally flip the clip and
        # swap the label between the paired classes. Off by default; enabled
        # only for the train dataset.
        if (
            label_int in self.flip_pair_map
            and self.flip_pair_prob > 0.0
            and torch.rand(()).item() < self.flip_pair_prob
        ):
            video_tensor = torch.flip(video_tensor, dims=[-1])
            label_int = self.flip_pair_map[label_int]

        label_tensor = torch.tensor(label_int, dtype=torch.long)
        return video_tensor, label_tensor
