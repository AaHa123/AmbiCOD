"""
Training script for SETR-COD (merged model).
Style adapted from setr_cod_map_train_pretrained.py, integrating with
the interface and architecture of setr_cod_merged.py.

Key features:
  - Uses setr_cod_merged.py (Gumbel Token Selector + 3-branch Boundary Head).
  - TensorBoard image/loss logging (including sparse & consist loss tracking).
  - CUDA AMP Mixed Precision Training.
  - Gumbel temperature linear annealing.
  - MAE validation and best checkpoint saving.
  - Unified loss: multi-level deep supervision + edge + sparse + consistency.
"""
import argparse
import logging
import os
import random
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
from torchvision.utils import make_grid

try:
    from tensorboardX import SummaryWriter
except ImportError:
    from torch.utils.tensorboard import SummaryWriter

# Import architecture, config, and combined loss from the merged script
from net.setr import SETRCOD, SETRCODConfig, count_parameters
from Utils.utils_j import adjust_lr, clip_gradient


# ─────────────────────────────────────────────
#  Basic Utilities
# ─────────────────────────────────────────────

def set_seed(seed: int = 42) -> None:
    """Fix random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.deterministic = False
    cudnn.benchmark = True


def get_temperature(epoch: int, total_epochs: int, t_start: float = 2.0, t_end: float = 0.1) -> float:
    """Linear decay for Gumbel Softmax temperature."""
    return t_start - (t_start - t_end) * (epoch / total_epochs)


def normalize_for_tb(x: torch.Tensor) -> torch.Tensor:
    x = x.detach().float().cpu()
    x_min = x.min()
    x_max = x.max()
    return (x - x_min) / (x_max - x_min + 1e-8)


def get_state_dict_for_save(model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    if isinstance(model, torch.nn.DataParallel):
        return model.module.state_dict()
    return model.state_dict()


SETRCOD_OUTPUT_KEYS = (
    "lateral_map_c",
    "lateral_map_3",
    "lateral_map_2",
    "lateral_map_1",
    "edge_map",
)


def setr_cod_outputs_to_dict(outputs: Any) -> Dict[str, torch.Tensor]:
    if isinstance(outputs, dict):
        if "lateral_map_1" in outputs and "mask_logits" not in outputs:
            outputs["mask_logits"] = outputs["lateral_map_1"]
        if "edge_map" in outputs and "edge_logits" not in outputs:
            outputs["edge_logits"] = outputs["edge_map"]
        return outputs
    if isinstance(outputs, tuple):
        if len(outputs) == 4:
            # Current SETR-COD returns (o3, o2, mask, oe).
            o3, o2, mask, edge = outputs
            return {
                "lateral_map_3": o3,
                "lateral_map_2": o2,
                "lateral_map_1": mask,
                "mask_logits": mask,
                "edge_map": edge,
                "edge_logits": edge,
            }
        if len(outputs) != len(SETRCOD_OUTPUT_KEYS):
            raise ValueError(
                f"SETRCOD output tuple must have 4 or {len(SETRCOD_OUTPUT_KEYS)} items, got {len(outputs)}"
            )
        mapped = dict(zip(SETRCOD_OUTPUT_KEYS, outputs))
        mapped["mask_logits"] = mapped["lateral_map_1"]
        mapped["edge_logits"] = mapped["edge_map"]
        return mapped
    raise TypeError(f"Unsupported SETRCOD output type: {type(outputs)}")


# -----------------------------------------------------------------------------
#  Loss Functions
# -----------------------------------------------------------------------------

def dice_loss(logits: torch.Tensor, target: torch.Tensor,
              eps: float = 1e-6) -> torch.Tensor:
    prob = torch.sigmoid(logits)
    target = target.float()
    dims = tuple(range(1, prob.ndim))
    inter = torch.sum(prob * target, dim=dims)
    union = torch.sum(prob, dim=dims) + torch.sum(target, dim=dims)
    return (1.0 - (2.0 * inter + eps) / (union + eps)).mean()


def dice_loss_prob(prob: torch.Tensor, target: torch.Tensor,
                   eps: float = 1e-6) -> torch.Tensor:
    prob = prob.float().clamp(0.0, 1.0)
    target = target.float()
    dims = tuple(range(1, prob.ndim))
    inter = torch.sum(prob * target, dim=dims)
    union = torch.sum(prob, dim=dims) + torch.sum(target, dim=dims)
    return (1.0 - (2.0 * inter + eps) / (union + eps)).mean()


def structure_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Weighted BCE + weighted IoU for COD/SOD mask supervision."""
    target = target.float()
    weight = 1.0 + 5.0 * torch.abs(F.avg_pool2d(target, kernel_size=31, stride=1, padding=15) - target)
    weight = torch.clamp(weight, min=1.0, max=10.0)  # Prevent numerical explosion

    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    wbce = (weight * bce).sum(dim=(2, 3)) / (weight.sum(dim=(2, 3)) + 1e-6)

    prob = torch.sigmoid(logits)
    inter = ((prob * target) * weight).sum(dim=(2, 3))
    union = ((prob + target) * weight).sum(dim=(2, 3))
    wiou = 1.0 - (inter + 1.0) / (union - inter + 1.0)
    return (wbce + wiou).mean()


def mask_to_boundary(mask: torch.Tensor, kernel_size: int = 3) -> torch.Tensor:
    if mask.ndim != 4:
        raise ValueError("mask must be [B, 1, H, W]")
    mask = (mask > 0.5).float()
    pad = kernel_size // 2
    dilated = F.max_pool2d(mask, kernel_size=kernel_size, stride=1, padding=pad)
    eroded = 1.0 - F.max_pool2d(1.0 - mask, kernel_size=kernel_size, stride=1, padding=pad)
    return (dilated - eroded).clamp(0.0, 1.0)


def _build_sobel_for_loss(device: torch.device):
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                      dtype=torch.float32, device=device).view(1, 1, 3, 3)
    return kx, kx.transpose(-1, -2)


def setr_cod_loss(
        outputs: Any,
        mask: torch.Tensor,
        edge_target: Optional[torch.Tensor] = None,
        lambda_edge: float = 3.0,
        lambda_sparse: float = 0.0,
        lambda_consist: float = 0.0,
) -> Dict[str, torch.Tensor]:
    """
    Unified training loss for SETR-COD (BGNet-style multi-level supervision + Gumbel regularization).

    Loss terms:
        1. Multi-level mask supervision (coarse / 3 / 2 / 1) with progressive weights
        2. Edge auxiliary loss (dice loss on boundary map)
        3. Sparse regularization (optional, for Gumbel token selection)
        4. Consistency regularization (optional, align token selection with mask gradient)
    """
    outputs = setr_cod_outputs_to_dict(outputs)
    mask = mask.float()

    # Prepare boundary target
    if edge_target is None:
        boundary = mask_to_boundary(mask)
    else:
        boundary = edge_target.float()
        if boundary.shape[-2:] != mask.shape[-2:]:
            boundary = F.interpolate(boundary, size=mask.shape[-2:], mode="nearest")
        boundary = (boundary > 0.5).float()

    # ── Multi-level deep supervision ────────────────────────────────────────
    lossc = structure_loss(outputs["lateral_map_c"], mask) if "lateral_map_c" in outputs else mask.new_tensor(0.0)
    loss3 = structure_loss(outputs["lateral_map_3"], mask) if "lateral_map_3" in outputs else mask.new_tensor(0.0)
    loss2 = structure_loss(outputs["lateral_map_2"], mask) if "lateral_map_2" in outputs else mask.new_tensor(0.0)
    loss1 = structure_loss(outputs["lateral_map_1"], mask)

    if "lateral_map_c" in outputs:
        loss_mask = 0.25 * lossc + 0.5 * loss3 + 0.75 * loss2 + loss1
    else:
        # Current model returns (o3, o2, mask, oe), i.e. two auxiliary masks
        # plus the final mask.
        loss_mask = 0.5 * loss3 + 0.75 * loss2 + loss1

    # ── Edge auxiliary loss ─────────────────────────────────────────────────
    edge_pred = outputs["edge_map"]
    if edge_pred.detach().min() >= 0 and edge_pred.detach().max() <= 1:
        loss_edge = dice_loss_prob(edge_pred, boundary)
    else:
        loss_edge = dice_loss(edge_pred, boundary)
    total = loss_mask + lambda_edge * loss_edge

    log = {
        "lossc": lossc.detach(),
        "loss3": loss3.detach(),
        "loss2": loss2.detach(),
        "loss1": loss1.detach(),
        "loss_edge": loss_edge.detach(),
        "loss_mask": loss_mask.detach(),
    }

    # ── Sparse regularization (Gumbel token budget) ────────────────────────
    if "sel_mask" in outputs and lambda_sparse > 0:
        loss_sparse = outputs["sel_mask"].mean()
        total = total + lambda_sparse * loss_sparse
        log["loss_sparse"] = loss_sparse.detach()

    # ── Consistency regularization (token mask ↔ mask gradient) ────────────
    if "sel_mask" in outputs and lambda_consist > 0:
        sel_mask = outputs["sel_mask"]  # (B, 1, N)
        B = sel_mask.shape[0]
        N = sel_mask.shape[2]

        # Validate token count is a perfect square
        side = int(torch.isqrt(torch.tensor(N)).item())
        assert side * side == N, \
            f"Token count N={N} must be a perfect square for spatial reshape (side={side})"

        kx, ky = _build_sobel_for_loss(mask.device)
        p = torch.sigmoid(outputs["mask_logits"].detach())
        gx = F.conv2d(p, kx.expand(1, 1, 3, 3), padding=1)
        gy = F.conv2d(p, ky.expand(1, 1, 3, 3), padding=1)
        gm = (gx ** 2 + gy ** 2).sqrt()
        gm_ds = F.adaptive_avg_pool2d(gm, (side, side))
        gn = gm_ds / (gm_ds.amax((1, 2, 3), keepdim=True) + 1e-6)
        loss_consist = F.mse_loss(sel_mask, gn.view(B, 1, N))

        total = total + lambda_consist * loss_consist
        log["loss_consist"] = loss_consist.detach()

    log["loss"] = total
    return log


# ─────────────────────────────────────────────
#  Training Loop
# ─────────────────────────────────────────────

def train_one_epoch(
        train_loader: Any,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        total_epoch: int,
        save_path: Path,
        writer: SummaryWriter,
        device: torch.device,
        cfg: SETRCODConfig,
        total_step: Optional[int] = None,
        grad_clip: float = 0.5,
        global_step: int = 0,
        log_interval: int = 20,
        use_amp: bool = True,
        scaler: Optional[torch.cuda.amp.GradScaler] = None,
) -> int:
    model.train()
    loss_all = 0.0
    epoch_step = 0
    total_step = total_step or len(train_loader)
    amp_enabled = use_amp and device.type == "cuda"

    if scaler is None:
        scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    try:
        for i, batch in enumerate(train_loader, start=1):
            # Compatibility with loaders returning edges or not
            if len(batch) == 3:
                images, masks, edges = batch
            elif len(batch) == 2:
                images, masks = batch
                edges = None
            else:
                raise ValueError("train_loader must return (images, masks) or (images, masks, edges)")

            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True).float()

            # Compute boundary on the fly if not provided
            if edges is not None:
                edges = edges.to(device, non_blocking=True).float()
            else:
                edges = mask_to_boundary(masks)

            optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=amp_enabled):
                outputs = setr_cod_outputs_to_dict(model(images))
                loss_dict = setr_cod_loss(
                    outputs,
                    masks,
                    edge_target=edges,
                    lambda_edge=cfg.lambda_edge,
                    lambda_sparse=cfg.lambda_sparse,
                    lambda_consist=cfg.lambda_consist,
                )
                loss = loss_dict["loss"]

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            clip_gradient(optimizer, grad_clip)
            scaler.step(optimizer)
            scaler.update()

            global_step += 1
            epoch_step += 1
            loss_all += float(loss.detach())

            # Logging & TensorBoard
            if i % log_interval == 0 or i == total_step or i == 1:
                lossc = float(loss_dict.get("lossc", 0.0))
                loss3 = float(loss_dict.get("loss3", 0.0))
                loss2 = float(loss_dict.get("loss2", 0.0))
                loss1 = float(loss_dict.get("loss1", 0.0))
                loss_e = float(loss_dict.get("loss_edge", 0.0))
                loss_sp = float(loss_dict.get("loss_sparse", 0.0))
                loss_con = float(loss_dict.get("loss_consist", 0.0))

                msg = (
                    "{} Epoch [{:03d}/{:03d}], Step [{:04d}/{:04d}], "
                    "[C: {:.4f}] [L3: {:.4f}] [L2: {:.4f}] [L1: {:.4f}] "
                    "[Edge: {:.4f}] [Sparse: {:.4f}] [Consist: {:.4f}] [Total: {:.4f}]"
                ).format(
                    datetime.now().strftime("%H:%M:%S"), epoch, total_epoch, i, total_step,
                    lossc, loss3, loss2, loss1, loss_e, loss_sp, loss_con, float(loss.detach())
                )
                print(msg)
                logging.info(msg)

                # Write scalars
                tb_losses = {
                    "Loss_coarse": lossc,
                    "Loss_lateral3": loss3,
                    "Loss_lateral2": loss2,
                    "Loss_lateral1": loss1,
                    "Loss_edge": loss_e,
                    "Loss_sparse": loss_sp,
                    "Loss_consist": loss_con,
                    "Loss_total": float(loss.detach()),
                }
                writer.add_scalars("Loss_Statistics", tb_losses, global_step=global_step)

                # Write images
                writer.add_image("RGB", make_grid(images[0].detach().cpu(), 1, normalize=True), global_step)
                writer.add_image("GT", make_grid(masks[0].detach().cpu(), 1, normalize=True), global_step)
                writer.add_image("Edge_GT", make_grid(edges[0].detach().cpu(), 1, normalize=True), global_step)
                writer.add_image(
                    "Pred_final",
                    normalize_for_tb(torch.sigmoid(outputs["mask_logits"][0]).squeeze(0)),
                    global_step, dataformats="HW"
                )

                # Safe edge prediction visualization
                edge_logit = outputs.get("edge_logits", outputs.get("edge_map", None))
                if edge_logit is not None:
                    writer.add_image(
                        "Pred_edge",
                        normalize_for_tb(torch.sigmoid(edge_logit[0]).squeeze(0)),
                        global_step, dataformats="HW"
                    )

        avg_loss = loss_all / max(epoch_step, 1)
        logging.info(f"[Train Info]: Epoch [{epoch:03d}/{total_epoch:03d}], Loss_AVG: {avg_loss:.4f}")
        writer.add_scalar("Loss-epoch", avg_loss, global_step=epoch)

        # Periodic checkpoint save
        if epoch % 80 == 0 or epoch == total_epoch:
            save_path.mkdir(parents=True, exist_ok=True)
            torch.save(get_state_dict_for_save(model), save_path / f"SETRCOD_{epoch}.pth")

    except KeyboardInterrupt:
        print("Keyboard Interrupt: save model and exit.")
        save_path.mkdir(parents=True, exist_ok=True)
        torch.save(get_state_dict_for_save(model), save_path / "SETRCOD_interrupt.pth")
        print("Save checkpoints successfully!")
        raise

    return global_step


# ─────────────────────────────────────────────
#  Validation Loop
# ─────────────────────────────────────────────

@torch.no_grad()
def validate(
        test_loader: Any,
        model: torch.nn.Module,
        epoch: int,
        save_path: Path,
        writer: SummaryWriter,
        device: torch.device,
        best_mae: float,
        best_epoch: int,
        max_samples: int = 0,
        use_amp: bool = True,
) -> tuple[float, int]:
    model.eval()
    mae_sum = 0.0
    amp_enabled = use_amp and device.type == "cuda"
    eval_count = test_loader.size if max_samples <= 0 else min(test_loader.size, max_samples)
    test_loader.index = 0

    for _ in range(eval_count):
        image, gt, name, img_for_post = test_loader.load_data()
        gt = np.asarray(gt, np.float32)
        gt /= 255.0 if gt.max() > 1 else 1.0
        image = image.to(device, non_blocking=True)

        with torch.cuda.amp.autocast(enabled=amp_enabled):
            outputs = setr_cod_outputs_to_dict(model(image))
            res = outputs["mask_logits"]
            res = F.interpolate(res, size=gt.shape, mode="bilinear", align_corners=False)
            res = torch.sigmoid(res).data.cpu().numpy().squeeze()

        mae_sum += np.sum(np.abs(res - gt)) / (gt.shape[0] * gt.shape[1])

    mae = mae_sum / max(eval_count, 1)
    writer.add_scalar("MAE", mae, global_step=epoch)
    print(f"Epoch: {epoch}, MAE: {mae:.4f}, bestMAE: {best_mae:.4f}, bestEpoch: {best_epoch}, "
          f"val_samples: {eval_count}/{test_loader.size}.")

    if epoch == 1 or mae < best_mae:
        best_mae = mae
        best_epoch = epoch
        save_path.mkdir(parents=True, exist_ok=True)
        torch.save(get_state_dict_for_save(model), save_path / "SETRCOD_best.pth")
        print(f"Save best model successfully! Best epoch: {epoch}, MAE: {mae:.4f}")

    logging.info(f"[Val Info]: Epoch:{epoch} MAE:{mae:.4f} bestEpoch:{best_epoch} bestMAE:{best_mae:.4f}")
    return best_mae, best_epoch


# ─────────────────────────────────────────────
#  Model Building & Argument Parsing
# ─────────────────────────────────────────────

def build_model(opt: argparse.Namespace) -> tuple[torch.nn.Module, SETRCODConfig]:
    cfg = SETRCODConfig(
        backbone=opt.backbone,
        pretrained_backbone=opt.pretrained_backbone,
        backbone_weight=opt.backbone_weight,
        token_ratio=opt.token_ratio,
        max_tokens=opt.max_tokens,
        token_ch=opt.token_ch,
        num_heads=opt.num_heads,
        temperature=2.0,  # Initial temperature
        nms_ks=opt.nms_ks,
        lambda_edge=opt.lambda_edge,
        lambda_sparse=opt.lambda_sparse,
        lambda_consist=opt.lambda_consist,
    )
    model = SETRCOD(cfg)

    if opt.load:
        state = torch.load(opt.load, map_location="cpu")
        if 'state_dict' in state:
            state = state['state_dict']
        model.load_state_dict(state, strict=False)
        print("Load model from", opt.load)

    print(f"SETR-COD params: {count_parameters(model) / 1e6:.2f}M")
    return model, cfg


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SETR-COD Training Script")
    # Training hyperparameters
    parser.add_argument("--epoch", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batchsize", type=int, default=20)
    parser.add_argument("--trainsize", type=int, default=384)
    parser.add_argument("--clip", type=float, default=0.5)
    parser.add_argument("--decay_rate", type=float, default=0.1)
    parser.add_argument("--decay_epoch", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42, help="random seed")

    # Model architecture
    parser.add_argument("--backbone", type=str, default="mobilevit_xs",
                        help="backbone name: tiny | res2net50 | pvtv2_b1 | mobilevit_xs | etc.")
    parser.add_argument("--pretrained_backbone", action="store_true", default=True)
    parser.add_argument("--backbone_weight", type=str, default="")
    parser.add_argument("--token_ratio", type=float, default=0.1)
    parser.add_argument("--max_tokens", type=int, default=128)
    parser.add_argument("--token_ch", type=int, default=128)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--nms_ks", type=int, default=5, help="NMS kernel size for token selection")

    # Loss weights
    parser.add_argument("--lambda_edge", type=float, default=3.0, help="edge auxiliary loss weight")
    parser.add_argument("--lambda_sparse", type=float, default=0.1, help="token sparsity regularization weight")
    parser.add_argument("--lambda_consist", type=float, default=0.5, help="consistency regularization weight")

    # Paths & environment
    parser.add_argument("--load", type=str, default=None)
    parser.add_argument("--train_root", type=str, default="./coddata/TrainDataset/")
    parser.add_argument("--val_root", type=str, default="./coddata/TestDataset/")
    parser.add_argument("--save_path", type=str, default="./checkpoints/SETRCOD_D/")
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--data_parallel", action="store_true")
    parser.add_argument("--amp", action="store_true", default=True, help="enable CUDA AMP")
    parser.add_argument("--val_interval", type=int, default=1,
                        help="validate every N epochs; use >1 only for quick debugging")
    parser.add_argument("--max_val_samples", type=int, default=0,
                        help="limit validation samples; 0 means full validation")
    return parser.parse_args()


# ─────────────────────────────────────────────
#  Main Entry
# ─────────────────────────────────────────────

def main() -> None:
    opt = parse_args()
    set_seed(opt.seed)
    os.environ["CUDA_VISIBLE_DEVICES"] = opt.gpu
    cudnn.benchmark = True

    save_path = Path(opt.save_path)
    save_path.mkdir(parents=True, exist_ok=True)

    # Logging setup
    logging.basicConfig(
        filename=save_path / "log.log",
        format="[%(asctime)s-%(levelname)s:%(message)s]",
        level=logging.INFO,
        filemode="a",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logging.info("=" * 60)
    logging.info("SETR-COD-Merged-Train Start")
    logging.info(f"Config: {vars(opt)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = build_model(opt)
    model = model.to(device)

    if opt.data_parallel and torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)
        print(f"DataParallel enabled with {torch.cuda.device_count()} GPUs")

    optimizer = torch.optim.Adam(model.parameters(), lr=opt.lr)
    writer = SummaryWriter(str(save_path / "summary"))
    scaler = torch.cuda.amp.GradScaler(enabled=opt.amp and device.type == "cuda")

    # Dataset loading
    try:
        from Utils.data_val import get_loader, test_dataset
    except ImportError:
        raise ImportError("Please ensure Utils.data_val (get_loader, test_dataset) is accessible.")

    print("Loading data...")
    train_loader = get_loader(
        image_root=os.path.join(opt.train_root, "Imgs/"),
        gt_root=os.path.join(opt.train_root, "GT/"),
        edge_root=os.path.join(opt.train_root, "Edge/"),
        batchsize=opt.batchsize,
        trainsize=opt.trainsize,
        num_workers=opt.num_workers,
    )

    val_loader_camo = test_dataset(
        image_root=os.path.join(opt.val_root, "CAMO/Image/"),
        gt_root=os.path.join(opt.val_root, "CAMO/GT/"),
        testsize=opt.trainsize,
    )

    total_step = len(train_loader)
    global_step = 0
    best_mae = 1.0
    best_epoch = 0

    print(f"Start training for {opt.epoch} epochs...")
    try:
        for epoch in range(1, opt.epoch + 1):
            # 1. Update learning rate
            adjust_lr(optimizer, opt.lr, epoch, opt.decay_rate, opt.decay_epoch)
            cur_lr = optimizer.param_groups[0]["lr"]
            writer.add_scalar("learning_rate", cur_lr, global_step=epoch)
            logging.info(f">>> current lr: {cur_lr:.6f}")

            '''
            # 2. Update Gumbel temperature (linear annealing)
            t = get_temperature(epoch, opt.epoch)
            if isinstance(model, torch.nn.DataParallel):
                model.module.set_temperature(t)
            else:
                model.set_temperature(t)
            writer.add_scalar("Gumbel_Temperature", t, global_step=epoch)
            '''
            # 3. Train one epoch
            global_step = train_one_epoch(
                train_loader=train_loader,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                total_epoch=opt.epoch,
                save_path=save_path,
                writer=writer,
                device=device,
                cfg=cfg,
                total_step=total_step,
                grad_clip=opt.clip,
                global_step=global_step,
                use_amp=opt.amp,
                scaler=scaler,
            )

            # Save latest checkpoint
            torch.save(get_state_dict_for_save(model), save_path / "SETRCOD_latest.pth")

            # 4. Validation
            do_validate = epoch == 1 or opt.val_interval <= 1 or epoch % opt.val_interval == 0
            if do_validate:
                best_mae, best_epoch = validate(
                    test_loader=val_loader_camo,
                    model=model,
                    epoch=epoch,
                    save_path=save_path,
                    writer=writer,
                    device=device,
                    best_mae=best_mae,
                    best_epoch=best_epoch,
                    max_samples=opt.max_val_samples,
                    use_amp=opt.amp,
                )
            else:
                msg = (f"Epoch: {epoch}, skip validation (val_interval={opt.val_interval}). "
                       f"bestMAE: {best_mae:.4f}, bestEpoch: {best_epoch}.")
                print(msg)
                logging.info(msg)

    finally:
        writer.close()
        print("Training finished. TensorBoard writer closed.")


if __name__ == "__main__":
    main()
