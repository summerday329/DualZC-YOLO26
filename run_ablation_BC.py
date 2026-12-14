import gc
import sys
import json
import time
import random
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(r".")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics import YOLO


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ResultLogger:
    def __init__(self, log_path: Path):
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self.log_path, "w", encoding="utf-8")

    def log(self, text: str = ""):
        print(text)
        self._file.write(text + "\n")
        self._file.flush()

    def close(self):
        if not self._file.closed:
            self._file.close()


def letterbox_img_and_mask(img: np.ndarray, mask: np.ndarray, target_hw=(288, 416)):
    th, tw = target_hw
    h, w = img.shape[:2]
    r = min(th / h, tw / w)
    nh, nw = int(round(h * r)), int(round(w * r))

    if (h, w) != (nh, nw):
        img_resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        mask_resized = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
    else:
        img_resized, mask_resized = img, mask

    dh, dw = th - nh, tw - nw
    top = dh // 2
    bottom = dh - top
    left = dw // 2
    right = dw - left

    img_pad = cv2.copyMakeBorder(
        img_resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    mask_pad = cv2.copyMakeBorder(
        mask_resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0
    )
    return img_pad, mask_pad


def build_or_load_packed_split(dataset_dir: Path, split: str, input_hw: tuple):
    cache_root = dataset_dir / "cache_ee"
    cache_root.mkdir(parents=True, exist_ok=True)
    h_in, w_in = input_hw
    pack_path = cache_root / f"{split}_{h_in}x{w_in}.pt"

    if pack_path.exists():
        data = torch.load(pack_path, map_location="cpu", weights_only=False)
        return data["imgs"], data["masks"], data["labels"], data["stems"]

    img_dir = dataset_dir / "images" / split
    mask_dir = dataset_dir / "masks" / split
    lbl_dir = dataset_dir / "labels" / split
    img_paths = sorted(
        [p for p in img_dir.iterdir() if p.suffix.lower() in [".jpg", ".png", ".jpeg"]]
    )

    n = len(img_paths)
    imgs_arr = np.empty((n, 3, h_in, w_in), dtype=np.uint8)
    masks_arr = np.empty((n, 1, h_in, w_in), dtype=np.uint8)
    labels_arr = np.empty((n,), dtype=np.float32)
    stems = []

    cv2.setNumThreads(0)
    t0 = time.time()
    for i, img_path in enumerate(img_paths):
        img = cv2.imread(str(img_path))
        mask_path = mask_dir / f"{img_path.stem}.png"
        mask = (
            cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask_path.exists()
            else np.zeros(img.shape[:2], dtype=np.uint8)
        )
        img_lb, mask_lb = letterbox_img_and_mask(img, mask, input_hw)
        img_rgb = cv2.cvtColor(img_lb, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)

        lbl_file = lbl_dir / f"{img_path.stem}.txt"
        has_def = 1.0 if (lbl_file.exists() and lbl_file.stat().st_size > 0) else 0.0

        imgs_arr[i] = img_rgb
        masks_arr[i, 0] = (mask_lb > 0).astype(np.uint8)
        labels_arr[i] = has_def
        stems.append(img_path.stem)

        if (i + 1) % 5000 == 0 or (i + 1) == n:
            print(f"  [Pack {dataset_dir.name}/{split}] {i + 1}/{n} ({time.time() - t0:.1f}s)")

    payload = {
        "imgs": torch.from_numpy(imgs_arr),
        "masks": torch.from_numpy(masks_arr),
        "labels": torch.from_numpy(labels_arr),
        "stems": stems,
    }
    torch.save(payload, pack_path)
    return payload["imgs"], payload["masks"], payload["labels"], payload["stems"]


class NaiveGAPGate(nn.Module):
    def __init__(self, in_ch: int = 128, mid_ch: int = 48):
        super().__init__()
        self.reduce = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.SiLU(inplace=True),
        )
        self.img_head = nn.Sequential(
            nn.Linear(mid_ch, 32),
            nn.SiLU(inplace=True),
            nn.Dropout(p=0.1),
            nn.Linear(32, 1),
        )

    def forward(self, feat: torch.Tensor):
        x = self.reduce(feat)
        g = F.adaptive_avg_pool2d(x, 1).flatten(1)
        img_logit = self.img_head(g).squeeze(1)
        return img_logit, None


class HighFreqEarlyExitGate(nn.Module):
    def __init__(self, in_ch: int = 128, mid_ch: int = 48):
        super().__init__()
        self.reduce = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.SiLU(inplace=True),
        )
        self.avg_pool = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)
        self.max_pool = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)

        self.hf_fuse = nn.Sequential(
            nn.Conv2d(mid_ch * 3, mid_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid_ch, mid_ch, kernel_size=3, padding=1, groups=mid_ch, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid_ch, mid_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.SiLU(inplace=True),
        )

        self.spatial_head = nn.Sequential(
            nn.Conv2d(mid_ch, 16, kernel_size=1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=1, bias=True),
        )

        self.img_head = nn.Sequential(
            nn.Linear(mid_ch * 2 + 3, 32),
            nn.SiLU(inplace=True),
            nn.Dropout(p=0.1),
            nn.Linear(32, 1),
        )

    def forward(self, feat: torch.Tensor):
        x = self.reduce(feat)
        x_avg = self.avg_pool(x)
        x_hf_peak = self.max_pool(x) - x_avg
        x_hf_abs = torch.abs(x - x_avg)

        f = self.hf_fuse(torch.cat([x, x_hf_peak, x_hf_abs], dim=1))
        spatial_logit = self.spatial_head(f)

        s_max = F.adaptive_max_pool2d(spatial_logit, 1).flatten(1)
        s_local = F.adaptive_max_pool2d(self.avg_pool(spatial_logit), 1).flatten(1)
        s_avg = F.adaptive_avg_pool2d(spatial_logit, 1).flatten(1)

        f_max = F.adaptive_max_pool2d(f, 1).flatten(1)
        f_avg = F.adaptive_avg_pool2d(f, 1).flatten(1)

        fused_vec = torch.cat([s_max, s_local, s_avg, f_max, f_avg], dim=1)
        img_logit = self.img_head(fused_vec).squeeze(1)
        return img_logit, spatial_logit


def extract_frozen_stage1(best_pt: Path, cut_layer: int, input_hw: tuple, device="cuda"):
    yolo_obj = YOLO(str(best_pt))
    full_params = sum(p.numel() for p in yolo_obj.model.parameters())
    modules = list(yolo_obj.model.model[: cut_layer + 1])
    for idx, m in enumerate(modules):
        assert m.f == -1, f"Layer {idx} has non-sequential input from={m.f}"

    stage1 = nn.Sequential(*modules).to(device)
    stage1.eval()
    for p in stage1.parameters():
        p.requires_grad = False

    stage1_params = sum(p.numel() for p in stage1.parameters())

    with torch.no_grad():
        dummy = torch.zeros(1, 3, input_hw[0], input_hw[1], device=device)
        cur = dummy
        f4_kb = 0.0
        for idx, m in enumerate(modules):
            cur = m(cur)
            if idx == 4:
                f4_kb = cur.numel() * 2 / 1024.0
        _, in_ch, fh, fw = cur.shape
        stride = input_hw[0] // fh
        cur_kb = cur.numel() * 2 / 1024.0

    if cut_layer <= 4:
        n_tensors = 1
        transfer_kb = cur_kb
    else:
        n_tensors = 2
        transfer_kb = f4_kb + cur_kb

    meta = {
        "cut_layer": cut_layer,
        "in_ch": in_ch,
        "stride": stride,
        "feat_hw": (fh, fw),
        "full_params": full_params,
        "stage1_params": stage1_params,
        "n_tensors": n_tensors,
        "transfer_kb_fp16": transfer_kb,
    }
    return stage1, meta


def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    order = np.argsort(-y_score)
    y_sorted = y_true[order]
    n_pos = np.sum(y_sorted == 1)
    n_neg = np.sum(y_sorted == 0)
    if n_pos == 0 or n_neg == 0:
        return 0.0
    tps = np.cumsum(y_sorted == 1)
    fps = np.cumsum(y_sorted == 0)
    tpr = np.concatenate([[0.0], tps / n_pos])
    fpr = np.concatenate([[0.0], fps / n_neg])
    trapz_fn = getattr(np, "trapezoid", np.trapz)
    return float(trapz_fn(tpr, fpr))


def compute_tnr_at_tpr(y_true: np.ndarray, y_score: np.ndarray, target_tpr: float = 0.99) -> float:
    def_scores = np.sort(y_score[y_true == 1])
    ok_scores = y_score[y_true == 0]
    if len(def_scores) == 0 or len(ok_scores) == 0:
        return 0.0
    miss_allowed = int(np.floor((1.0 - target_tpr) * len(def_scores)))
    tau = def_scores[miss_allowed] if miss_allowed < len(def_scores) else def_scores[-1]
    return float(np.mean(ok_scores < tau))


def compute_gate_loss(
    img_logit: torch.Tensor,
    spatial_logit,
    labels: torch.Tensor,
    masks_full: torch.Tensor,
    stride: int,
    lambda_fn: float = 5.0,
    spatial_weight: float = 1.0,
):
    bce_img = F.binary_cross_entropy_with_logits(
        img_logit,
        labels,
        pos_weight=torch.tensor([lambda_fn], device=img_logit.device, dtype=img_logit.dtype),
    )
    if spatial_logit is None or spatial_weight <= 0.0:
        return bce_img

    mask_down = F.max_pool2d(masks_full, kernel_size=stride, stride=stride)
    if mask_down.shape[-2:] != spatial_logit.shape[-2:]:
        mask_down = F.interpolate(mask_down, size=spatial_logit.shape[-2:], mode="nearest")

    bce_sp = F.binary_cross_entropy_with_logits(
        spatial_logit,
        mask_down,
        pos_weight=torch.tensor([8.0], device=spatial_logit.device, dtype=spatial_logit.dtype),
    )

    pos_idx = labels > 0.5
    if torch.any(pos_idx):
        probs = torch.sigmoid(spatial_logit[pos_idx])
        targets = mask_down[pos_idx]
        inter = (probs * targets).sum(dim=(1, 2, 3))
        denom = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3)) + 1e-6
        dice_loss = (1.0 - (2.0 * inter + 1e-6) / denom).mean()
    else:
        dice_loss = torch.tensor(0.0, device=img_logit.device)

    return bce_img + spatial_weight * (bce_sp + 0.5 * dice_loss)


@torch.no_grad()
def precompute_stage1_features(stage1: nn.Module, imgs_u8: torch.Tensor, batch_size: int = 256, device="cuda"):
    stage1.eval()
    feats = []
    n = imgs_u8.shape[0]
    for i in range(0, n, batch_size):
        b_imgs = imgs_u8[i : i + batch_size].to(device, non_blocking=True).float().div_(255.0)
        with torch.amp.autocast("cuda"):
            f = stage1(b_imgs)
        feats.append(f.half().cpu())
    return torch.cat(feats, dim=0)


@torch.no_grad()
def infer_gate_from_cached_feat(gate: nn.Module, cached_f: torch.Tensor, batch_size: int = 512, device="cuda"):
    gate.eval()
    scores_list = []
    n = cached_f.shape[0]
    for i in range(0, n, batch_size):
        f_b = cached_f[i : i + batch_size].to(device, non_blocking=True)
        with torch.amp.autocast("cuda"):
            img_logit, _ = gate(f_b)
            scores = torch.sigmoid(img_logit)
        scores_list.append(scores.float().cpu().numpy())
    return np.concatenate(scores_list)


@torch.no_grad()
def infer_gate_from_u8_imgs(stage1: nn.Module, gate: nn.Module, imgs_u8: torch.Tensor, batch_size: int = 256, device="cuda"):
    stage1.eval()
    gate.eval()
    scores_list = []
    n = imgs_u8.shape[0]
    for i in range(0, n, batch_size):
        b_imgs = imgs_u8[i : i + batch_size].to(device, non_blocking=True).float().div_(255.0)
        with torch.amp.autocast("cuda"):
            f = stage1(b_imgs)
            img_logit, _ = gate(f)
            scores = torch.sigmoid(img_logit)
        scores_list.append(scores.float().cpu().numpy())
    return np.concatenate(scores_list)


def gpu_augment_batch(imgs_f: torch.Tensor, masks_f: torch.Tensor):
    bsz = imgs_f.shape[0]
    dev = imgs_f.device

    flip_h = torch.rand(bsz, device=dev) < 0.5
    if flip_h.any():
        imgs_f[flip_h] = torch.flip(imgs_f[flip_h], dims=[3])
        masks_f[flip_h] = torch.flip(masks_f[flip_h], dims=[3])

    flip_v = torch.rand(bsz, device=dev) < 0.5
    if flip_v.any():
        imgs_f[flip_v] = torch.flip(imgs_f[flip_v], dims=[2])
        masks_f[flip_v] = torch.flip(masks_f[flip_v], dims=[2])

    jitter = torch.rand(bsz, device=dev) < 0.4
    if jitter.any():
        k = int(jitter.sum().item())
        alpha = torch.empty((k, 1, 1, 1), device=dev).uniform_(0.85, 1.15)
        beta = torch.empty((k, 1, 1, 1), device=dev).uniform_(-0.05, 0.05)
        imgs_f[jitter] = torch.clamp(imgs_f[jitter] * alpha + beta, 0.0, 1.0)

    return imgs_f, masks_f


def calibrate_neyman_pearson(cal_scores: np.ndarray, cal_labels: np.ndarray, alphas=(0.005, 0.01, 0.02)):
    def_scores = np.sort(cal_scores[cal_labels == 1])
    n_def = len(def_scores)
    out = {}
    for alpha in alphas:
        if alpha <= 0.0:
            tau = max(1e-6, float(def_scores[0]) * 0.95)
        else:
            idx = int(np.floor(alpha * (n_def + 1))) - 1
            if idx < 0:
                tau = max(1e-6, float(def_scores[0]) * 0.95)
            else:
                tau = float(def_scores[min(idx, n_def - 1)])
        out[alpha] = tau
    return out


def get_or_cache_stage2_confs(
    best_pt: Path, test_img_dir: Path, input_hw: tuple, cache_json: Path, batch: int = 128
):
    if cache_json.exists():
        with open(cache_json, "r", encoding="utf-8") as f:
            return json.load(f)

    model = YOLO(str(best_pt))
    stem_to_conf = {}
    results = model.predict(
        source=str(test_img_dir),
        imgsz=list(input_hw),
        conf=0.05,
        batch=batch,
        device=0,
        stream=True,
        verbose=False,
    )
    for res in results:
        stem = Path(res.path).stem
        max_conf = (
            float(res.boxes.conf.max().item())
            if (res.boxes is not None and len(res.boxes) > 0)
            else 0.0
        )
        stem_to_conf[stem] = max_conf

    cache_json.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_json, "w", encoding="utf-8") as f:
        json.dump(stem_to_conf, f)
    return stem_to_conf


def train_and_eval_variant(
    variant_cfg: dict,
    stage1: nn.Module,
    stage1_meta: dict,
    train_tensors: tuple,
    cal_feat: torch.Tensor,
    cal_labels_np: np.ndarray,
    test_tensors: tuple,
    static_pred_def: np.ndarray,
    static_fnr: float,
    static_fpr: float,
    save_dir: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    logger: ResultLogger,
    device: str = "cuda",
):
    seed_everything(42)
    name = variant_cfg["name"]
    gate_type = variant_cfg["gate_type"]
    lambda_fn = variant_cfg["lambda_fn"]
    spatial_weight = variant_cfg["spatial_weight"]
    in_ch = stage1_meta["in_ch"]
    stride = stage1_meta["stride"]

    if gate_type == "naive_gap":
        gate = NaiveGAPGate(in_ch=in_ch, mid_ch=48).to(device)
    else:
        gate = HighFreqEarlyExitGate(in_ch=in_ch, mid_ch=48).to(device)

    gate_params = sum(p.numel() for p in gate.parameters())
    total_ee_params = stage1_meta["stage1_params"] + gate_params
    param_pct = total_ee_params / stage1_meta["full_params"] * 100.0

    optimizer = torch.optim.AdamW(gate.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda")

    train_imgs, train_masks, train_labels = train_tensors
    n_train = train_imgs.shape[0]

    best_score = -1.0
    best_epoch = 0
    best_ckpt = save_dir / f"{name}_best.pt"
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        gate.train()
        stage1.eval()
        perm = torch.randperm(n_train)
        loss_sum = 0.0
        n_steps = 0

        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            b_imgs = torch.index_select(train_imgs, 0, idx).to(device, non_blocking=True).float().div_(255.0)
            b_masks = torch.index_select(train_masks, 0, idx).to(device, non_blocking=True).float()
            b_labels = torch.index_select(train_labels, 0, idx).to(device, non_blocking=True)

            b_imgs, b_masks = gpu_augment_batch(b_imgs, b_masks)

            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad(), torch.amp.autocast("cuda"):
                f = stage1(b_imgs)
            with torch.amp.autocast("cuda"):
                img_logit, spatial_logit = gate(f)
                loss = compute_gate_loss(
                    img_logit,
                    spatial_logit,
                    b_labels,
                    b_masks,
                    stride=stride,
                    lambda_fn=lambda_fn,
                    spatial_weight=spatial_weight,
                )
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            loss_sum += loss.item()
            n_steps += 1

        scheduler.step()

        cal_scores = infer_gate_from_cached_feat(gate, cal_feat, batch_size=512, device=device)
        auroc = compute_auroc(cal_labels_np, cal_scores)
        tnr99 = compute_tnr_at_tpr(cal_labels_np, cal_scores, target_tpr=0.99)
        composite = 0.6 * auroc + 0.4 * tnr99

        if composite > best_score:
            best_score = composite
            best_epoch = epoch
            torch.save(
                {
                    "gate_state_dict": gate.state_dict(),
                    "variant_cfg": variant_cfg,
                    "stage1_meta": stage1_meta,
                    "epoch": epoch,
                    "cal_auroc": auroc,
                },
                best_ckpt,
            )

    train_sec = time.time() - t_start

    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    gate.load_state_dict(ckpt["gate_state_dict"])

    cal_scores = infer_gate_from_cached_feat(gate, cal_feat, batch_size=512, device=device)
    test_imgs, test_labels_np = test_tensors
    test_scores = infer_gate_from_u8_imgs(stage1, gate, test_imgs, batch_size=256, device=device)

    cal_auroc = compute_auroc(cal_labels_np, cal_scores)
    test_auroc = compute_auroc(test_labels_np, test_scores)
    taus = calibrate_neyman_pearson(cal_scores, cal_labels_np, alphas=(0.005, 0.01, 0.02))

    is_def = test_labels_np == 1
    is_ok = test_labels_np == 0
    n_def = int(np.sum(is_def))
    n_ok = int(np.sum(is_ok))
    n_all = len(test_labels_np)

    op_metrics = {}
    for alpha, tau in taus.items():
        exited = test_scores < tau
        ee_pred_def = (~exited) & static_pred_def

        ok_exit = float(np.mean(exited[is_ok])) * 100.0
        def_exit = float(np.mean(exited[is_def])) * 100.0
        all_exit = float(np.mean(exited)) * 100.0

        ee_fn = int(np.sum(is_def & (~ee_pred_def)))
        ee_fp = int(np.sum(is_ok & ee_pred_def))
        ee_fnr = ee_fn / max(1, n_def) * 100.0
        ee_fpr = ee_fp / max(1, n_ok) * 100.0
        ee_acc = (n_all - ee_fn - ee_fp) / n_all * 100.0

        op_metrics[alpha] = {
            "tau": tau,
            "ok_exit": ok_exit,
            "def_exit": def_exit,
            "all_exit": all_exit,
            "ee_fnr": ee_fnr,
            "dfnr": ee_fnr - static_fnr,
            "ee_fpr": ee_fpr,
            "dfpr": ee_fpr - static_fpr,
            "ee_acc": ee_acc,
        }

    m1 = op_metrics[0.01]
    logger.log(
        f"  Done [{name:<16}] ({train_sec:5.1f}s, BestEp={best_epoch:02d}) | "
        f"CalAUC={cal_auroc:.4f}, TestAUC={test_auroc:.4f} | "
        f"@a=1.0%: OK_Exit={m1['ok_exit']:6.2f}%, All_Exit={m1['all_exit']:6.2f}%, "
        f"dFNR={m1['dfnr']:+5.2f}%, dFPR={m1['dfpr']:+5.2f}%, Acc={m1['ee_acc']:6.2f}%"
    )

    return {
        "name": name,
        "desc": variant_cfg["desc"],
        "cut_layer": stage1_meta["cut_layer"],
        "stride": stage1_meta["stride"],
        "n_tensors": stage1_meta["n_tensors"],
        "transfer_kb": stage1_meta["transfer_kb_fp16"],
        "gate_params_k": gate_params / 1e3,
        "s1_gate_params_k": total_ee_params / 1e3,
        "param_pct": param_pct,
        "cal_auroc": cal_auroc,
        "test_auroc": test_auroc,
        "ops": op_metrics,
        "train_sec": train_sec,
    }


def run_dataset_ablation_BC(
    ds_tag: str,
    dataset_dir: Path,
    best_pt: Path,
    input_hw: tuple,
    epochs: int,
    batch_size: int,
    logger: ResultLogger,
    eval_conf: float = 0.15,
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    save_dir = ROOT / "result" / "ablation_gate" / ds_tag
    save_dir.mkdir(parents=True, exist_ok=True)

    logger.log("\n" + "=" * 96)
    logger.log(f"[Dataset Ablation B & C] {ds_tag} | Input HW={input_hw} | Epochs={epochs} | Batch={batch_size}")
    logger.log("=" * 96)

    t0 = time.time()
    tr_imgs, tr_masks, tr_labels, _ = build_or_load_packed_split(dataset_dir, "train", input_hw)
    ca_imgs, _, ca_labels, _ = build_or_load_packed_split(dataset_dir, "cal", input_hw)
    te_imgs, _, te_labels, te_stems = build_or_load_packed_split(dataset_dir, "test", input_hw)
    ca_labels_np = ca_labels.numpy()
    te_labels_np = te_labels.numpy()
    logger.log(
        f"Packed tensors loaded in {time.time() - t0:.1f}s | "
        f"Train={len(tr_labels)}, Cal={len(ca_labels)}, Test={len(te_labels)}"
    )

    conf_cache = save_dir / f"static_test_confs_{input_hw[0]}x{input_hw[1]}.json"
    stem_to_conf = get_or_cache_stage2_confs(
        best_pt, dataset_dir / "images" / "test", input_hw=input_hw, cache_json=conf_cache, batch=128
    )
    stage2_confs = np.array([stem_to_conf.get(s, 0.0) for s in te_stems], dtype=np.float32)

    is_def = te_labels_np == 1
    is_ok = te_labels_np == 0
    static_pred_def = stage2_confs >= eval_conf
    static_fn = int(np.sum(is_def & (~static_pred_def)))
    static_fp = int(np.sum(is_ok & static_pred_def))
    static_fnr = static_fn / max(1, int(np.sum(is_def))) * 100.0
    static_fpr = static_fp / max(1, int(np.sum(is_ok))) * 100.0
    static_acc = (len(te_labels_np) - static_fn - static_fp) / len(te_labels_np) * 100.0
    logger.log(
        f"Static Baseline (conf={eval_conf:.2f}): "
        f"FNR={static_fnr:.2f}% (FN={static_fn}), FPR={static_fpr:.2f}% (FP={static_fp}), Acc={static_acc:.2f}%"
    )

    logger.log("\n--- Running Table B: Gate Architecture & Loss Ablation (Cut = Layer 04) ---")
    s1_l4, meta_l4 = extract_frozen_stage1(best_pt, cut_layer=4, input_hw=input_hw, device=device)
    cal_f_l4 = precompute_stage1_features(s1_l4, ca_imgs, batch_size=256, device=device)

    table_b_configs = [
        {"name": "G0_Naive_GAP",   "desc": "GAP + BCE (lam=1, no HF, no Mask)",  "gate_type": "naive_gap", "lambda_fn": 1.0,  "spatial_weight": 0.0},
        {"name": "G1_HF_Only",     "desc": "HF-EEG + BCE (lam=1, no Mask)",      "gate_type": "hf_eeg",    "lambda_fn": 1.0,  "spatial_weight": 0.0},
        {"name": "G2_HF_Mask_L1",  "desc": "HF-EEG + Mask + BCE (lam=1)",        "gate_type": "hf_eeg",    "lambda_fn": 1.0,  "spatial_weight": 1.0},
        {"name": "G3a_HF_Mask_L3", "desc": "HF-EEG + Mask + AsymBCE (lam=3)",    "gate_type": "hf_eeg",    "lambda_fn": 3.0,  "spatial_weight": 1.0},
        {"name": "G3b_HF_Mask_L5", "desc": "HF-EEG + Mask + AsymBCE (lam=5)*",   "gate_type": "hf_eeg",    "lambda_fn": 5.0,  "spatial_weight": 1.0},
        {"name": "G3c_HF_Mask_L10","desc": "HF-EEG + Mask + AsymBCE (lam=10)",   "gate_type": "hf_eeg",    "lambda_fn": 10.0, "spatial_weight": 1.0},
    ]

    table_b_results = []
    res_l4_ours = None
    for cfg in table_b_configs:
        r = train_and_eval_variant(
            variant_cfg=cfg,
            stage1=s1_l4,
            stage1_meta=meta_l4,
            train_tensors=(tr_imgs, tr_masks, tr_labels),
            cal_feat=cal_f_l4,
            cal_labels_np=ca_labels_np,
            test_tensors=(te_imgs, te_labels_np),
            static_pred_def=static_pred_def,
            static_fnr=static_fnr,
            static_fpr=static_fpr,
            save_dir=save_dir,
            epochs=epochs,
            batch_size=batch_size,
            lr=1.5e-3,
            logger=logger,
            device=device,
        )
        table_b_results.append(r)
        if cfg["name"] == "G3b_HF_Mask_L5":
            res_l4_ours = r

    del s1_l4, cal_f_l4
    torch.cuda.empty_cache()

    logger.log("\n--- Running Table C: Cut-Layer Position Ablation (L2 vs L4 vs L6) ---")
    table_c_results = []

    for cut_layer, cname, cdesc in [
        (2, "Cut_L2_4x",  "Layer 02 (P2, 4x, 64ch)"),
        (4, "Cut_L4_8x",  "Layer 04 (P3, 8x, 128ch, Ours)"),
        (6, "Cut_L6_16x", "Layer 06 (P4, 16x, 128ch)"),
    ]:
        if cut_layer == 4 and res_l4_ours is not None:
            r_copy = dict(res_l4_ours)
            r_copy["name"] = cname
            r_copy["desc"] = cdesc
            table_c_results.append(r_copy)
            logger.log(f"  Reused [{cname:<16}] from G3b_HF_Mask_L5 (identical config & seed).")
            continue

        s1_c, meta_c = extract_frozen_stage1(best_pt, cut_layer=cut_layer, input_hw=input_hw, device=device)
        cal_f_c = precompute_stage1_features(s1_c, ca_imgs, batch_size=256, device=device)
        cfg_c = {
            "name": cname,
            "desc": cdesc,
            "gate_type": "hf_eeg",
            "lambda_fn": 5.0,
            "spatial_weight": 1.0,
        }
        r_c = train_and_eval_variant(
            variant_cfg=cfg_c,
            stage1=s1_c,
            stage1_meta=meta_c,
            train_tensors=(tr_imgs, tr_masks, tr_labels),
            cal_feat=cal_f_c,
            cal_labels_np=ca_labels_np,
            test_tensors=(te_imgs, te_labels_np),
            static_pred_def=static_pred_def,
            static_fnr=static_fnr,
            static_fpr=static_fpr,
            save_dir=save_dir,
            epochs=epochs,
            batch_size=batch_size,
            lr=1.5e-3,
            logger=logger,
            device=device,
        )
        table_c_results.append(r_c)
        del s1_c, cal_f_c
        torch.cuda.empty_cache()

    lines = [
        "",
        "=" * 114,
        f"[PAPER TABLE B] Gate Mechanism Ablation on {ds_tag} (Cut=Layer 04, Input={input_hw}, Static FNR={static_fnr:.2f}%, FPR={static_fpr:.2f}%)",
        "=" * 114,
        f"{'Variant':<16} | {'Gate(K)':>7} | {'CalAUC':>6} | {'TstAUC':>6} | "
        f"{'OK@0.5%':>7} | {'dFNR@0.5':>8} | {'OK@1.0%':>7} | {'All@1.0%':>8} | {'dFNR@1.0':>8} | {'dFPR@1.0':>8} | {'Acc@1.0%':>8}",
        "-" * 114,
    ]
    for r in table_b_results:
        m05 = r["ops"][0.005]
        m10 = r["ops"][0.01]
        lines.append(
            f"{r['name']:<16} | {r['gate_params_k']:7.2f} | {r['cal_auroc']:6.4f} | {r['test_auroc']:6.4f} | "
            f"{m05['ok_exit']:6.2f}% | {m05['dfnr']:+7.2f}% | {m10['ok_exit']:6.2f}% | {m10['all_exit']:7.2f}% | "
            f"{m10['dfnr']:+7.2f}% | {m10['dfpr']:+7.2f}% | {m10['ee_acc']:7.2f}%"
        )

    lines.extend([
        "",
        "=" * 114,
        f"[PAPER TABLE C] Cut-Layer Position Ablation on {ds_tag} (HF-EEG+Mask+lam=5, Input={input_hw})",
        "=" * 114,
        f"{'CutPoint':<12} | {'Stride':>6} | {'S1+G(K)':>7} | {'Param%':>6} | {'Tensors':>7} | {'FP16(KB)':>8} | "
        f"{'TstAUC':>6} | {'OK@1.0%':>7} | {'All@1.0%':>8} | {'dFNR@1.0':>8} | {'dFPR@1.0':>8}",
        "-" * 114,
    ])
    for r in table_c_results:
        m10 = r["ops"][0.01]
        lines.append(
            f"{r['name']:<12} | {str(r['stride'])+'x':>6} | {r['s1_gate_params_k']:7.2f} | {r['param_pct']:5.2f}% | "
            f"{r['n_tensors']:7d} | {r['transfer_kb']:8.1f} | {r['test_auroc']:6.4f} | {m10['ok_exit']:6.2f}% | "
            f"{m10['all_exit']:7.2f}% | {m10['dfnr']:+7.2f}% | {m10['dfpr']:+7.2f}%"
        )
    lines.append("=" * 114 + "\n")

    summary_block = "\n".join(lines)
    logger.log(summary_block)
    (save_dir / "ablation_BC_tables.txt").write_text(summary_block, encoding="utf-8")

    del tr_imgs, tr_masks, tr_labels, ca_imgs, ca_labels, te_imgs, te_labels
    gc.collect()
    torch.cuda.empty_cache()

    return summary_block


if __name__ == "__main__":
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    global_log = ROOT / "result" / "logs" / f"ablation_BC_{ts}.txt"
    logger = ResultLogger(global_log)

    all_tables = []
    try:
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        logger.log(f"Run Time : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.log(f"Device   : {gpu_name} | PyTorch {torch.__version__}")

        blk_ksdd2 = run_dataset_ablation_BC(
            ds_tag="ksdd2_ee",
            dataset_dir=ROOT / "datasets" / "ksdd2_ee",
            best_pt=ROOT / "result" / "baseline" / "ksdd2_yolo26n_static" / "weights" / "best.pt",
            input_hw=(640, 256),
            epochs=35,
            batch_size=64,
            logger=logger,
            eval_conf=0.15,
        )
        all_tables.append(blk_ksdd2)

        blk_sev = run_dataset_ablation_BC(
            ds_tag="severstal_ee",
            dataset_dir=ROOT / "datasets" / "severstal_ee",
            best_pt=ROOT / "result" / "baseline" / "severstal_yolo26n_static" / "weights" / "best.pt",
            input_hw=(288, 416),
            epochs=12,
            batch_size=256,
            logger=logger,
            eval_conf=0.15,
        )
        all_tables.append(blk_sev)

        combined_path = ROOT / "result" / "ablation_gate" / "table_B_C_summary.txt"
        combined_path.write_text("\n".join(all_tables), encoding="utf-8")
        logger.log(f"\n[Saved] Table B/C summary saved to: {combined_path}")
    finally:
        logger.close()
        print(f"\n[Done] Full log saved to: {global_log}")
