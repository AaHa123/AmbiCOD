from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from net.setr import SETRCOD, SETRCODConfig, count_parameters


DATA_NAMES = ("CAMO", "CHAMELEON", "COD10K", "NC4K")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
GT_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trainsize", type=int, default=384, help="testing size")
    parser.add_argument("--test_dataset_path", type=str, default="./coddata/TestDataset/")
    parser.add_argument("--save_root", type=str, default="./res/SETRCOD_D/")
    parser.add_argument("--pth_path", type=str, default="./checkpoints/SETRCOD_D/SETRCOD_best.pth")
    parser.add_argument("--datasets", type=str, nargs="+", default=list(DATA_NAMES))
    parser.add_argument("--gpu", type=str, default="0")

    parser.add_argument("--backbone", type=str, default="mobilevit_xs")
    parser.add_argument("--pretrained_backbone", action="store_true", default=True)
    parser.add_argument("--backbone_weight", type=str, default="")
    parser.add_argument("--token_ratio", type=float, default=0.1)
    parser.add_argument("--max_tokens", type=int, default=128)
    parser.add_argument("--token_ch", type=int, default=128)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--nms_ks", type=int, default=5)
    parser.add_argument("--save_proposal", action="store_true", help="also save edge proposal maps")
    parser.add_argument("--edge_thresh", type=float, default=0.35, help="threshold for thin edge visualization")
    return parser.parse_args()


def build_model(opt: argparse.Namespace) -> torch.nn.Module:
    cfg = SETRCODConfig(
        backbone=opt.backbone,
        pretrained_backbone=opt.pretrained_backbone,
        backbone_weight=opt.backbone_weight,
        token_ratio=opt.token_ratio,
        max_tokens=opt.max_tokens,
        token_ch=opt.token_ch,
        num_heads=opt.num_heads,
        nms_ks=opt.nms_ks,
    )
    model = SETRCOD(cfg)
    print(f"SETR-COD params: {count_parameters(model) / 1e6:.2f}M")
    return model


def load_checkpoint(model: torch.nn.Module, ckpt_path: str, device: torch.device) -> None:
    state: Any = torch.load(ckpt_path, map_location=device)
    if isinstance(state, dict):
        for key in ("state_dict", "model", "model_state", "model_state_dict"):
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break
    if not isinstance(state, dict):
        raise TypeError(f"Unsupported checkpoint format: {type(state)}")

    state = {str(k).replace("module.", "", 1): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=True)
    print(f"Loaded checkpoint: {ckpt_path} | missing={len(missing)} unexpected={len(unexpected)}")
    if missing:
        print("Missing keys sample:", missing[:8])
    if unexpected:
        print("Unexpected keys sample:", unexpected[:8])


def to_uint8_prob(logits: torch.Tensor, size: tuple[int, int]) -> np.ndarray:
    logits = F.interpolate(logits, size=size, mode="bilinear", align_corners=False)
    prob = torch.sigmoid(logits).detach().cpu().numpy().squeeze()
    prob = np.clip(prob, 0.0, 1.0)
    return (prob * 255).astype(np.uint8)


def to_prob(logits: torch.Tensor, size: tuple[int, int]) -> np.ndarray:
    logits = F.interpolate(logits, size=size, mode="bilinear", align_corners=False)
    prob = torch.sigmoid(logits).detach().cpu().numpy().squeeze()
    return np.clip(prob, 0.0, 1.0)


def extract_mask_logits(outputs: Any) -> torch.Tensor:
    if isinstance(outputs, dict):
        return outputs["mask_logits"]
    if isinstance(outputs, (tuple, list)):
        if len(outputs) == 0:
            raise ValueError("Model returned an empty output tuple/list")
        # Current SETRCOD returns (o3, o2, o1, mask, oe); use the refined mask.
        if len(outputs) >= 4:
            return outputs[2] #3
        return outputs[-1]
    if torch.is_tensor(outputs):
        return outputs
    raise TypeError(f"Unsupported model output type: {type(outputs)}")


def boundary_from_mask(mask_u8: np.ndarray, radius: int = 1) -> np.ndarray:
    binary = (mask_u8 >= 128).astype(np.uint8) * 255
    kernel = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    dilated = cv2.dilate(binary, kernel, iterations=1)
    eroded = cv2.erode(binary, kernel, iterations=1)
    return cv2.subtract(dilated, eroded)


def thin_edge_from_prob(edge_prob: np.ndarray, mask_u8: np.ndarray, thresh: float) -> np.ndarray:
    edge_u8 = (np.clip(edge_prob, 0.0, 1.0) * 255).astype(np.uint8)
    edge_u8 = cv2.GaussianBlur(edge_u8, (3, 3), 0)

    # Keep only local maxima so the saved map reads as a contour, not a heat blob.
    dilated = cv2.dilate(edge_u8, np.ones((3, 3), np.uint8), iterations=1)
    local_max = edge_u8 == dilated
    binary = ((edge_u8 >= int(thresh * 255)) & local_max).astype(np.uint8) * 255

    # Suppress texture responses away from the predicted object boundary.
    mask_boundary = boundary_from_mask(mask_u8, radius=2)
    support = cv2.dilate(mask_boundary, np.ones((7, 7), np.uint8), iterations=1)
    return cv2.bitwise_and(binary, support)


def write_image(path: Path, image: np.ndarray) -> None:
    ok = cv2.imwrite(str(path), image)
    if not ok:
        raise IOError(f"Failed to write image: {path}")


def find_subdir(base: Path, names: tuple[str, ...]) -> Path:
    for name in names:
        path = base / name
        if path.is_dir():
            return path
    available = [p.name for p in base.iterdir() if p.is_dir()] if base.is_dir() else []
    raise FileNotFoundError(f"Cannot find any of {names} under {base}. Available dirs: {available}")


def list_images(root: Path, exts: tuple[str, ...]) -> list[Path]:
    return sorted([p for p in root.iterdir() if p.is_file() and p.suffix.lower() in exts])


class FlexibleTestDataset:
    def __init__(self, image_root: Path, gt_root: Path, testsize: int) -> None:
        self.image_root = image_root
        self.gt_root = gt_root
        self.testsize = testsize
        self.images = list_images(image_root, IMAGE_EXTS)
        self.gts = list_images(gt_root, GT_EXTS)

        if not self.images:
            raise FileNotFoundError(f"No test images found in {image_root}")
        if not self.gts:
            raise FileNotFoundError(f"No GT masks found in {gt_root}")

        gt_by_stem = {p.stem: p for p in self.gts}
        self.pairs = [(img, gt_by_stem[img.stem]) for img in self.images if img.stem in gt_by_stem]
        if not self.pairs:
            raise RuntimeError(
                f"No image/GT filename-stem matches in {image_root} and {gt_root}. "
                f"First image={self.images[0].name}, first gt={self.gts[0].name}"
            )

        self.size = len(self.pairs)
        self.index = 0
        self.transform = transforms.Compose([
            transforms.Resize((self.testsize, self.testsize)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def load_data(self):
        image_path, gt_path = self.pairs[self.index]
        image = Image.open(image_path).convert("RGB")
        gt = Image.open(gt_path).convert("L")
        tensor = self.transform(image).unsqueeze(0)

        name = image_path.with_suffix(".png").name
        self.index = (self.index + 1) % self.size
        return tensor, gt, name


@torch.no_grad()
def run_dataset(
    model: torch.nn.Module,
    data_name: str,
    opt: argparse.Namespace,
    device: torch.device,
) -> None:
    data_path = Path(opt.test_dataset_path) / data_name
    image_root = find_subdir(data_path, ("Image", "Imgs", "images", "imgs"))
    gt_root = find_subdir(data_path, ("GT", "Gt", "gt", "Mask", "Masks", "mask", "masks"))
    loader = FlexibleTestDataset(image_root, gt_root, opt.trainsize)

    save_base = Path(opt.save_root) / data_name
    mask_dir = save_base / "Mask"
    mask_dir.mkdir(parents=True, exist_ok=True)

    proposal_dir = save_base / "EdgeProposal"
    if opt.save_proposal:
        proposal_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[{data_name}] images={loader.size} -> {save_base}")
    print(f"  image_root={image_root}")
    print(f"  gt_root={gt_root}")
    for i in range(loader.size):
        image, gt, name = loader.load_data()
        gt_np = np.asarray(gt, np.float32)
        image = image.to(device, non_blocking=True)

        outputs = model(image)
        mask_logits = extract_mask_logits(outputs)
        mask = to_uint8_prob(mask_logits, gt_np.shape)

        write_image(mask_dir / name, mask)

        print(f"> {data_name} [{i + 1:04d}/{loader.size:04d}] {name}")


def main() -> None:
    opt = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = opt.gpu
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_model(opt).to(device)
    load_checkpoint(model, opt.pth_path, device)
    model.eval()

    for data_name in opt.datasets:
        run_dataset(model, data_name, opt, device)


if __name__ == "__main__":
    main()
