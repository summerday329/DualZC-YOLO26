import sys
import json
import random
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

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


def letterbox_img_and_mask(img: np.ndarray, mask: np.ndarray, target_hw=(640, 256)):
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


class DefectGateDataset(Dataset):
    def __init__(self, dataset_dir: Path, split: str, input_hw=(640, 256), augment: bool = False):
        self.img_dir = dataset_dir / "images" / split
        self.mask_dir = dataset_dir / "masks" / split
        self.lbl_dir = dataset_dir / "labels" / split
        self.input_hw = input_hw
        self.augment = augment

        self.img_paths = sorted(
            [p for p in self.img_dir.iterdir() if p.suffix.lower() in [".jpg", ".png", ".jpeg"]]
        )
        self.labels = []
        for p in self.img_paths:
            lbl_file = self.lbl_dir / f"{p.stem}.txt"
            has_def = 1.0 if (lbl_file.exists() and lbl_file.stat().st_size > 0) else 0.0
            self.labels.append(has_def)

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        img = cv2.imread(str(img_path))
        mask_path = self.mask_dir / f"{img_path.stem}.png"
        if mask_path.exists():
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        else:
            mask = np.zeros(img.shape[:2], dtype=np.uint8)

        img, mask = letterbox_img_and_mask(img, mask, self.input_hw)

        if self.augment:
            if random.random() < 0.5:
                img = np.ascontiguousarray(img[:, ::-1])
                mask = np.ascontiguousarray(mask[:, ::-1])
            if random.random() < 0.5:
                img = np.ascontiguousarray(img[::-1, :])
                mask = np.ascontiguousarray(mask[::-1, :])
            if random.random() < 0.4:
                alpha = random.uniform(0.85, 1.15)
                beta = random.uniform(-12.0, 12.0)
                img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)
        img_tensor = torch.from_numpy(img_rgb).float().div_(255.0)
        mask_tensor = torch.from_numpy((mask > 0).astype(np.float32)).unsqueeze(0)
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        return img_tensor, mask_tensor, label, img_path.stem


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

    def forward(self, f4: torch.Tensor):
        x = self.reduce(f4)
        x_avg = self.avg_pool(x)
        x_hf_peak = self.max_pool(x) - x_avg
        x_hf_abs = torch.abs(x - x_avg)

        feat = self.hf_fuse(torch.cat([x, x_hf_peak, x_hf_abs], dim=1))
        spatial_logit = self.spatial_head(feat)

        s_max = F.adaptive_max_pool2d(spatial_logit, 1).flatten(1)
        s_local = F.adaptive_max_pool2d(self.avg_pool(spatial_logit), 1).flatten(1)
        s_avg = F.adaptive_avg_pool2d(spatial_logit, 1).flatten(1)

        f_max = F.adaptive_max_pool2d(feat, 1).flatten(1)
        f_avg = F.adaptive_avg_pool2d(feat, 1).flatten(1)

        fused_vec = torch.cat([s_max, s_local, s_avg, f_max, f_avg], dim=1)
        img_logit = self.img_head(fused_vec).squeeze(1)
        return img_logit, spatial_logit


def extract_frozen_stage1(best_pt: Path, cut_layer: int = 4, device="cuda"):
    yolo_obj = YOLO(str(best_pt))
    modules = list(yolo_obj.model.model[: cut_layer + 1])
    for idx, m in enumerate(modules):
        assert m.f == -1, f"Layer {idx} has non-sequential input from={m.f}; cannot split sequentially"
    stage1 = nn.Sequential(*modules).to(device)
    stage1.eval()
    for p in stage1.parameters():
        p.requires_grad = False
    return stage1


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


def asymmetric_gate_loss(
    img_logit: torch.Tensor,
    spatial_logit: torch.Tensor,
    labels: torch.Tensor,
    masks_full: torch.Tensor,
    lambda_fn: float = 5.0,
    spatial_weight: float = 1.0,
):
    bce_img = F.binary_cross_entropy_with_logits(
        img_logit,
        labels,
        pos_weight=torch.tensor([lambda_fn], device=img_logit.device, dtype=img_logit.dtype),
    )

    mask_down = F.max_pool2d(masks_full, kernel_size=8, stride=8)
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

    total = bce_img + spatial_weight * (bce_sp + 0.5 * dice_loss)
    return total, bce_img.item(), (bce_sp + 0.5 * dice_loss).item()


@torch.no_grad()
def infer_gate_scores(stage1: nn.Module, gate: nn.Module, loader: DataLoader, device="cuda"):
    stage1.eval()
    gate.eval()
    all_scores, all_labels, all_stems = [], [], []
    for imgs, _, labels, stems in loader:
        imgs = imgs.to(device, non_blocking=True)
        with torch.amp.autocast("cuda"):
            f4 = stage1(imgs)
            img_logit, _ = gate(f4)
            scores = torch.sigmoid(img_logit)
        all_scores.append(scores.float().cpu().numpy())
        all_labels.append(labels.numpy())
        all_stems.extend(stems)
    return np.concatenate(all_scores), np.concatenate(all_labels), all_stems


def calibrate_neyman_pearson(cal_scores: np.ndarray, cal_labels: np.ndarray, alphas=(0.0, 0.005, 0.01, 0.02, 0.03, 0.05)):
    def_scores = np.sort(cal_scores[cal_labels == 1])
    ok_scores = cal_scores[cal_labels == 0]
    n_def = len(def_scores)

    calib_table = {}
    for alpha in alphas:
        if alpha <= 0.0:
            tau = max(1e-6, float(def_scores[0]) * 0.95)
        else:
            idx = int(np.floor(alpha * (n_def + 1))) - 1
            if idx < 0:
                tau = max(1e-6, float(def_scores[0]) * 0.95)
            else:
                idx = min(idx, n_def - 1)
                tau = float(def_scores[idx])

        cal_ok_exit = float(np.mean(ok_scores < tau)) * 100.0
        cal_def_miss = float(np.mean(def_scores < tau)) * 100.0
        calib_table[alpha] = {
            "tau": tau,
            "cal_ok_exit_pct": cal_ok_exit,
            "cal_def_miss_pct": cal_def_miss,
        }
    return calib_table


def get_stage2_test_confs(best_pt: Path, test_img_dir: Path, input_hw=(640, 256), batch: int = 64):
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
    return stem_to_conf


def run_early_exit_experiment(
    exp_name: str,
    dataset_dir: Path,
    best_pt: Path,
    input_hw: tuple,
    logger: ResultLogger,
    epochs: int = 35,
    batch: int = 64,
    lr: float = 1.5e-3,
    lambda_fn: float = 5.0,
    eval_conf: float = 0.15,
    workers: int = 4,
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    save_dir = ROOT / "result" / "early_exit" / exp_name
    save_dir.mkdir(parents=True, exist_ok=True)

    logger.log("=" * 80)
    logger.log(f"[Early-Exit Experiment] {exp_name}")
    logger.log(f"Timestamp : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.log(f"Baseline  : {best_pt}")
    logger.log(f"Input HW  : {input_hw} | Cut Layer: Layer 04 (8x, 128ch) | lambda_FN={lambda_fn}")
    logger.log("=" * 80)

    train_ds = DefectGateDataset(dataset_dir, "train", input_hw=input_hw, augment=True)
    cal_ds = DefectGateDataset(dataset_dir, "cal", input_hw=input_hw, augment=False)
    test_ds = DefectGateDataset(dataset_dir, "test", input_hw=input_hw, augment=False)

    train_loader = DataLoader(
        train_ds, batch_size=batch, shuffle=True, num_workers=workers, pin_memory=True, drop_last=False
    )
    cal_loader = DataLoader(
        cal_ds, batch_size=batch, shuffle=False, num_workers=workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch, shuffle=False, num_workers=workers, pin_memory=True
    )

    stage1 = extract_frozen_stage1(best_pt, cut_layer=4, device=device)
    gate = HighFreqEarlyExitGate(in_ch=128, mid_ch=48).to(device)

    stage1_params = sum(p.numel() for p in stage1.parameters())
    gate_params = sum(p.numel() for p in gate.parameters())
    full_params = sum(p.numel() for p in YOLO(str(best_pt)).model.parameters())
    logger.log(
        f"Params | Full YOLO26n: {full_params/1e6:.3f}M | "
        f"Stage1(L0-L4): {stage1_params/1e3:.2f}K ({stage1_params/full_params*100:.2f}%) | "
        f"HF-EEG Gate: {gate_params/1e3:.2f}K ({gate_params/full_params*100:.2f}%) | "
        f"Stage1+Gate Total: {(stage1_params+gate_params)/1e3:.2f}K "
        f"({(stage1_params+gate_params)/full_params*100:.2f}%)"
    )

    optimizer = torch.optim.AdamW(gate.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda")

    best_score = -1.0
    best_gate_path = save_dir / "gate_best.pt"

    logger.log("-" * 80)
    logger.log("Training HF-EEG (Stage 1 strictly frozen in eval mode)...")
    for epoch in range(1, epochs + 1):
        gate.train()
        stage1.eval()
        loss_sum = 0.0
        n_batches = 0

        for imgs, masks, labels, _ in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad(), torch.amp.autocast("cuda"):
                f4 = stage1(imgs)
            with torch.amp.autocast("cuda"):
                img_logit, spatial_logit = gate(f4)
                loss, _, _ = asymmetric_gate_loss(
                    img_logit, spatial_logit, labels, masks, lambda_fn=lambda_fn
                )

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.item()
            n_batches += 1

        scheduler.step()

        cal_scores, cal_labels, _ = infer_gate_scores(stage1, gate, cal_loader, device=device)
        auroc = compute_auroc(cal_labels, cal_scores)
        tnr99 = compute_tnr_at_tpr(cal_labels, cal_scores, target_tpr=0.99)
        composite = 0.6 * auroc + 0.4 * tnr99

        if composite > best_score:
            best_score = composite
            torch.save(
                {
                    "gate_state_dict": gate.state_dict(),
                    "in_ch": 128,
                    "mid_ch": 48,
                    "cut_layer": 4,
                    "input_hw": input_hw,
                    "cal_auroc": auroc,
                    "cal_tnr99": tnr99,
                    "epoch": epoch,
                },
                best_gate_path,
            )

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            logger.log(
                f"  Epoch {epoch:02d}/{epochs:02d} | Loss={loss_sum/max(1,n_batches):.4f} | "
                f"Cal AUROC={auroc:.4f} | Cal TNR@99%TPR={tnr99*100:5.2f}% | BestScore={best_score:.4f}"
            )

    ckpt = torch.load(best_gate_path, map_location=device, weights_only=False)
    gate.load_state_dict(ckpt["gate_state_dict"])
    cal_scores, cal_labels, _ = infer_gate_scores(stage1, gate, cal_loader, device=device)
    test_scores, test_labels, test_stems = infer_gate_scores(stage1, gate, test_loader, device=device)

    cal_auroc = compute_auroc(cal_labels, cal_scores)
    test_auroc = compute_auroc(test_labels, test_scores)

    alphas = (0.0, 0.005, 0.01, 0.02, 0.03, 0.05)
    calib_table = calibrate_neyman_pearson(cal_scores, cal_labels, alphas=alphas)

    stem_to_conf = get_stage2_test_confs(
        best_pt, dataset_dir / "images" / "test", input_hw=input_hw, batch=batch
    )
    stage2_confs = np.array([stem_to_conf.get(s, 0.0) for s in test_stems], dtype=np.float32)

    is_def = test_labels == 1
    is_ok = test_labels == 0
    n_def_test = int(np.sum(is_def))
    n_ok_test = int(np.sum(is_ok))

    static_pred_def = stage2_confs >= eval_conf
    static_fn = int(np.sum(is_def & (~static_pred_def)))
    static_fp = int(np.sum(is_ok & static_pred_def))
    static_fnr = static_fn / max(1, n_def_test) * 100.0
    static_fpr = static_fp / max(1, n_ok_test) * 100.0
    static_acc = (len(test_labels) - static_fn - static_fp) / len(test_labels) * 100.0

    report = [
        "",
        "-" * 80,
        f"[Calibration & End-to-End Test Results] (Test N={len(test_labels)}: OK={n_ok_test}, Def={n_def_test})",
        f"Gate Best Epoch : {ckpt['epoch']} | Cal AUROC: {cal_auroc:.4f} | Test AUROC: {test_auroc:.4f}",
        f"Static Baseline (Input {input_hw}, conf={eval_conf:.2f}): "
        f"FNR={static_fnr:.2f}% (FN={static_fn}), FPR={static_fpr:.2f}% (FP={static_fp}), Acc={static_acc:.2f}%",
        "-" * 80,
        f"{'Alpha':>6} | {'Tau*':>8} | {'OK_Exit%':>8} | {'All_Exit%':>9} | {'GateMiss%':>9} | "
        f"{'EE_FNR%':>8} | {'dFNR%':>7} | {'EE_FPR%':>8} | {'dFPR%':>7} | {'EE_Acc%':>7}",
        "-" * 80,
    ]

    saved_calib = {
        "exp_name": exp_name,
        "best_pt": str(best_pt),
        "gate_pt": str(best_gate_path),
        "input_hw": list(input_hw),
        "cut_layer": 4,
        "eval_conf": eval_conf,
        "cal_auroc": cal_auroc,
        "test_auroc": test_auroc,
        "static_fnr_pct": static_fnr,
        "static_fpr_pct": static_fpr,
        "operating_points": {},
    }

    best_yield_row = None
    for alpha in alphas:
        tau = calib_table[alpha]["tau"]
        exited = test_scores < tau
        ee_pred_def = (~exited) & static_pred_def

        ok_exit_pct = float(np.mean(exited[is_ok])) * 100.0
        def_exit_pct = float(np.mean(exited[is_def])) * 100.0
        all_exit_pct = float(np.mean(exited)) * 100.0

        ee_fn = int(np.sum(is_def & (~ee_pred_def)))
        ee_fp = int(np.sum(is_ok & ee_pred_def))
        ee_fnr = ee_fn / max(1, n_def_test) * 100.0
        ee_fpr = ee_fp / max(1, n_ok_test) * 100.0
        ee_acc = (len(test_labels) - ee_fn - ee_fp) / len(test_labels) * 100.0
        dfnr = ee_fnr - static_fnr
        dfpr = ee_fpr - static_fpr

        report.append(
            f"{alpha*100:5.1f}% | {tau:8.5f} | {ok_exit_pct:7.2f}% | {all_exit_pct:8.2f}% | {def_exit_pct:8.2f}% | "
            f"{ee_fnr:7.2f}% | {dfnr:+6.2f}% | {ee_fpr:7.2f}% | {dfpr:+6.2f}% | {ee_acc:6.2f}%"
        )

        saved_calib["operating_points"][f"alpha_{alpha:.3f}"] = {
            "alpha": alpha,
            "tau": tau,
            "ok_exit_pct": ok_exit_pct,
            "def_exit_pct": def_exit_pct,
            "all_exit_pct": all_exit_pct,
            "ee_fnr_pct": ee_fnr,
            "delta_fnr_pct": dfnr,
            "ee_fpr_pct": ee_fpr,
            "delta_fpr_pct": dfpr,
            "ee_acc_pct": ee_acc,
        }
        if abs(alpha - 0.01) < 1e-6:
            best_yield_row = (tau, ok_exit_pct / 100.0, def_exit_pct / 100.0)

    if best_yield_row is not None:
        tau_ref, r_ok, r_def = best_yield_row
        report.append("-" * 80)
        report.append(f"[Production-Line Yield Sweep at alpha=1.0%, tau*={tau_ref:.5f}]")
        report.append(f"  Measured OK Exit Rate = {r_ok*100:.2f}%, Defect Exit Rate = {r_def*100:.2f}%")
        for rho in (0.50, 0.80, 0.90, 0.95, 0.98, 0.99):
            exp_exit = rho * r_ok + (1.0 - rho) * r_def
            report.append(f"  Yield rho={rho*100:5.1f}% -> Expected Early-Exit Rate = {exp_exit*100:6.2f}%")

    report.append("=" * 80 + "\n")
    summary_text = "\n".join(report)
    logger.log(summary_text)

    (save_dir / "ee_eval_summary.txt").write_text(summary_text, encoding="utf-8")
    with open(save_dir / "calibration_config.json", "w", encoding="utf-8") as jf:
        json.dump(saved_calib, jf, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    seed_everything(42)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    global_log = ROOT / "result" / "logs" / f"early_exit_{ts}.txt"
    logger = ResultLogger(global_log)

    try:
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        logger.log(f"Run Time : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.log(f"Device   : {gpu_name} | PyTorch {torch.__version__}\n")

        run_early_exit_experiment(
            exp_name="ksdd2_yolo26n_hfeeg_L4",
            dataset_dir=ROOT / "datasets" / "ksdd2_ee",
            best_pt=ROOT / "result" / "baseline" / "ksdd2_yolo26n_static" / "weights" / "best.pt",
            input_hw=(640, 256),
            logger=logger,
            epochs=40,
            batch=64,
            lr=1.5e-3,
            lambda_fn=5.0,
            eval_conf=0.15,
            workers=4,
        )

        run_early_exit_experiment(
            exp_name="severstal_yolo26n_hfeeg_L4",
            dataset_dir=ROOT / "datasets" / "severstal_ee",
            best_pt=ROOT / "result" / "baseline" / "severstal_yolo26n_static" / "weights" / "best.pt",
            input_hw=(288, 416),
            logger=logger,
            epochs=30,
            batch=128,
            lr=1.5e-3,
            lambda_fn=5.0,
            eval_conf=0.15,
            workers=4,
        )
    finally:
        logger.close()
        print(f"\n[Done] All early-exit gate experiment results saved to: {global_log}")
