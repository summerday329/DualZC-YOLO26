import gc
import sys
import json
import time
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode
import torchvision.models as tvm

ROOT = Path(r".")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ee_modules  # noqa: F401
from ee_modules import HighFreqEarlyExitGate
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionValidator


_EXITED_STEMS = set()


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _empty_pred(pred):
    if isinstance(pred, torch.Tensor):
        return pred[:0]
    if isinstance(pred, dict):
        out = {}
        for k, v in pred.items():
            if isinstance(v, torch.Tensor):
                out[k] = v[:0]
            elif isinstance(v, (list, tuple)):
                out[k] = type(v)()
            else:
                out[k] = v
        return out
    return pred


class EEDetectionValidator(DetectionValidator):
    def update_metrics(self, preds, batch):
        im_files = batch.get("im_file", [])
        if _EXITED_STEMS and im_files:
            new_preds = []
            for pred, im_path in zip(preds, im_files):
                if Path(im_path).stem in _EXITED_STEMS:
                    new_preds.append(_empty_pred(pred))
                else:
                    new_preds.append(pred)
            preds = new_preds
        return super().update_metrics(preds, batch)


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


class MobileNetV3CascadeGate(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        net = None
        if pretrained:
            try:
                net = tvm.mobilenet_v3_small(weights=tvm.MobileNet_V3_Small_Weights.DEFAULT)
            except Exception as e:
                print(f"[Warn] Failed to download MobileNetV3-Small pretrained weights ({e}); falling back to random initialization.")
        if net is None:
            net = tvm.mobilenet_v3_small(weights=None)

        in_features = net.classifier[-1].in_features
        net.classifier[-1] = nn.Linear(in_features, 1)
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = (x - self.mean.to(x.dtype)) / self.std.to(x.dtype)
        return self.net(x_norm).squeeze(1)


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


def gpu_augment_imgs_only(imgs_f: torch.Tensor) -> torch.Tensor:
    bsz = imgs_f.shape[0]
    dev = imgs_f.device
    flip_h = torch.rand(bsz, device=dev) < 0.5
    if flip_h.any():
        imgs_f[flip_h] = torch.flip(imgs_f[flip_h], dims=[3])
    flip_v = torch.rand(bsz, device=dev) < 0.5
    if flip_v.any():
        imgs_f[flip_v] = torch.flip(imgs_f[flip_v], dims=[2])
    jitter = torch.rand(bsz, device=dev) < 0.4
    if jitter.any():
        k = int(jitter.sum().item())
        alpha = torch.empty((k, 1, 1, 1), device=dev).uniform_(0.85, 1.15)
        beta = torch.empty((k, 1, 1, 1), device=dev).uniform_(-0.05, 0.05)
        imgs_f[jitter] = torch.clamp(imgs_f[jitter] * alpha + beta, 0.0, 1.0)
    return imgs_f


def measure_gflops_safe(module: nn.Module, input_hw: tuple, device: str = "cuda") -> float:
    try:
        module.eval()
        p = next(module.parameters())
        dummy = torch.zeros(1, 3, input_hw[0], input_hw[1], device=p.device, dtype=p.dtype)
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            _ = module(dummy)
        return float(fc.get_total_flops()) / 1e9
    except Exception:
        return -1.0


def measure_m4_stage1_gflops(baseline_pt: Path, gate_ckpt_path: Path, input_hw: tuple, device: str = "cuda") -> float:
    try:
        yolo_obj = YOLO(str(baseline_pt))
        s1 = nn.Sequential(*list(yolo_obj.model.model[:5])).to(device).eval()
        ckpt = torch.load(gate_ckpt_path, map_location=device, weights_only=False)
        gate = HighFreqEarlyExitGate(in_ch=128, mid_ch=48).to(device).eval()
        gate.load_state_dict(ckpt["gate_state_dict"])

        class _S1Gate(nn.Module):
            def __init__(self, a, b):
                super().__init__()
                self.a, self.b = a, b

            def forward(self, x):
                return self.b(self.a(x))

        wrapper = _S1Gate(s1, gate).to(device).eval()
        g = measure_gflops_safe(wrapper, input_hw, device=device)
        del yolo_obj, s1, gate, wrapper
        torch.cuda.empty_cache()
        return g
    except Exception:
        return -1.0


def get_ours_gate_routing(
    baseline_pt: Path,
    gate_ckpt_path: Path,
    dataset_dir: Path,
    input_hw: tuple,
    alpha: float = 0.01,
    device: str = "cuda",
):
    h_in, w_in = input_hw
    cache_root = dataset_dir / "cache_ee"
    cal_pack = torch.load(cache_root / f"cal_{h_in}x{w_in}.pt", map_location="cpu", weights_only=False)
    test_pack = torch.load(cache_root / f"test_{h_in}x{w_in}.pt", map_location="cpu", weights_only=False)

    yolo_obj = YOLO(str(baseline_pt))
    stage1 = nn.Sequential(*list(yolo_obj.model.model[:5])).to(device).eval()
    ckpt = torch.load(gate_ckpt_path, map_location=device, weights_only=False)
    gate = HighFreqEarlyExitGate(in_ch=128, mid_ch=48).to(device).eval()
    gate.load_state_dict(ckpt["gate_state_dict"])

    @torch.no_grad()
    def _score(imgs_u8: torch.Tensor, batch_size: int = 256):
        out = []
        for i in range(0, imgs_u8.shape[0], batch_size):
            b = imgs_u8[i : i + batch_size].to(device, non_blocking=True).float().div_(255.0)
            with torch.amp.autocast("cuda"):
                logit, _ = gate(stage1(b))
                p = torch.sigmoid(logit)
            out.append(p.float().cpu().numpy())
        return np.concatenate(out)

    cal_scores = _score(cal_pack["imgs"])
    cal_labels = cal_pack["labels"].numpy()
    test_scores = _score(test_pack["imgs"])
    test_labels = test_pack["labels"].numpy()
    test_stems = test_pack["stems"]

    def_scores = np.sort(cal_scores[cal_labels == 1])
    n_def = len(def_scores)
    idx = int(np.floor(alpha * (n_def + 1))) - 1
    tau = max(1e-6, float(def_scores[0]) * 0.95) if idx < 0 else float(def_scores[min(idx, n_def - 1)])

    exited_mask = test_scores < tau
    exited_stems = {s for s, ex in zip(test_stems, exited_mask) if ex}
    ok_exit_pct = float(np.mean(exited_mask[test_labels == 0])) * 100.0
    def_exit_pct = float(np.mean(exited_mask[test_labels == 1])) * 100.0
    all_exit_pct = float(np.mean(exited_mask)) * 100.0

    del yolo_obj, stage1, gate, cal_pack, test_pack
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "tau": tau,
        "exited_mask": exited_mask,
        "exited_stems": exited_stems,
        "test_labels": test_labels,
        "test_stems": test_stems,
        "ok_exit_pct": ok_exit_pct,
        "def_exit_pct": def_exit_pct,
        "all_exit_pct": all_exit_pct,
    }


def train_and_route_mobilenetv3_cascade(
    dataset_dir: Path,
    input_hw: tuple,
    save_dir: Path,
    epochs: int,
    batch_size: int,
    logger: ResultLogger,
    alpha: float = 0.01,
    lambda_fn: float = 5.0,
    device: str = "cuda",
):
    seed_everything(42)
    save_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = save_dir / "mnv3_best.pt"
    done_flag = save_dir / ".train_done"

    h_in, w_in = input_hw
    cache_root = dataset_dir / "cache_ee"
    tr_pack = torch.load(cache_root / f"train_{h_in}x{w_in}.pt", map_location="cpu", weights_only=False)
    ca_pack = torch.load(cache_root / f"cal_{h_in}x{w_in}.pt", map_location="cpu", weights_only=False)
    te_pack = torch.load(cache_root / f"test_{h_in}x{w_in}.pt", map_location="cpu", weights_only=False)

    model = MobileNetV3CascadeGate(pretrained=True).to(device)
    mnv3_params_m = sum(p.numel() for p in model.parameters()) / 1e6
    mnv3_gflops = measure_gflops_safe(model, input_hw, device=device)

    @torch.no_grad()
    def _infer(imgs_u8: torch.Tensor, bs: int = 256):
        model.eval()
        out = []
        for i in range(0, imgs_u8.shape[0], bs):
            b = imgs_u8[i : i + bs].to(device, non_blocking=True).float().div_(255.0)
            with torch.amp.autocast("cuda"):
                p = torch.sigmoid(model(b))
            out.append(p.float().cpu().numpy())
        return np.concatenate(out)

    ca_labels = ca_pack["labels"].numpy()
    te_labels = te_pack["labels"].numpy()
    te_stems = te_pack["stems"]

    if done_flag.exists() and best_ckpt.exists():
        logger.log(f"  [Resume] Found completed MobileNetV3-Small checkpoint: {best_ckpt}")
    else:
        logger.log(
            f"  Training MobileNetV3-Small Cascade Stage-1 "
            f"(Params={mnv3_params_m:.3f}M, GFLOPs={mnv3_gflops:.3f}, Epochs={epochs})..."
        )
        tr_imgs, tr_labels = tr_pack["imgs"], tr_pack["labels"]
        n_train = tr_imgs.shape[0]
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
        scaler = torch.amp.GradScaler("cuda")
        pos_w = torch.tensor([lambda_fn], device=device)

        best_score = -1.0
        t0 = time.time()
        for ep in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(n_train)
            loss_sum, steps = 0.0, 0
            for st in range(0, n_train, batch_size):
                idx = perm[st : st + batch_size]
                b_imgs = torch.index_select(tr_imgs, 0, idx).to(device, non_blocking=True).float().div_(255.0)
                b_lbls = torch.index_select(tr_labels, 0, idx).to(device, non_blocking=True)
                b_imgs = gpu_augment_imgs_only(b_imgs)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda"):
                    logits = model(b_imgs)
                    loss = F.binary_cross_entropy_with_logits(logits, b_lbls, pos_weight=pos_w)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                loss_sum += loss.item()
                steps += 1
            scheduler.step()

            ca_scores = _infer(ca_pack["imgs"])
            auroc = compute_auroc(ca_labels, ca_scores)
            tnr99 = compute_tnr_at_tpr(ca_labels, ca_scores, target_tpr=0.99)
            comp = 0.6 * auroc + 0.4 * tnr99
            if comp > best_score:
                best_score = comp
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "input_hw": input_hw,
                        "epoch": ep,
                        "cal_auroc": auroc,
                        "cal_tnr99": tnr99,
                    },
                    best_ckpt,
                )
            if ep == 1 or ep % 5 == 0 or ep == epochs:
                logger.log(
                    f"    MNv3 Ep {ep:02d}/{epochs:02d} | Loss={loss_sum/max(1,steps):.4f} | "
                    f"CalAUC={auroc:.4f} | TNR@99={tnr99*100:5.2f}%"
                )

        done_flag.write_text(f"completed in {time.time() - t0:.1f}s\n", encoding="utf-8")

    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    cal_scores = _infer(ca_pack["imgs"])
    test_scores = _infer(te_pack["imgs"])
    cal_auc = compute_auroc(ca_labels, cal_scores)
    test_auc = compute_auroc(te_labels, test_scores)

    def_scores = np.sort(cal_scores[ca_labels == 1])
    n_def = len(def_scores)
    idx = int(np.floor(alpha * (n_def + 1))) - 1
    tau = max(1e-6, float(def_scores[0]) * 0.95) if idx < 0 else float(def_scores[min(idx, n_def - 1)])

    exited_mask = test_scores < tau
    exited_stems = {s for s, ex in zip(te_stems, exited_mask) if ex}
    ok_exit_pct = float(np.mean(exited_mask[te_labels == 0])) * 100.0
    def_exit_pct = float(np.mean(exited_mask[te_labels == 1])) * 100.0
    all_exit_pct = float(np.mean(exited_mask)) * 100.0

    calib_info = {
        "tau": tau,
        "cal_auroc": cal_auc,
        "test_auroc": test_auc,
        "ok_exit_pct": ok_exit_pct,
        "def_exit_pct": def_exit_pct,
        "all_exit_pct": all_exit_pct,
        "mnv3_params_m": mnv3_params_m,
        "mnv3_gflops": mnv3_gflops,
        "input_hw": list(input_hw),
    }
    (save_dir / "mnv3_calib.json").write_text(json.dumps(calib_info, indent=2), encoding="utf-8")
    logger.log(
        f"  [MNv3 Cascade Gate] CalAUC={cal_auc:.4f}, TestAUC={test_auc:.4f} | "
        f"tau*={tau:.5f} | OK_Exit={ok_exit_pct:.2f}%, All_Exit={all_exit_pct:.2f}%"
    )

    del model, tr_pack, ca_pack, te_pack
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "tau": tau,
        "cal_auroc": cal_auc,
        "test_auroc": test_auc,
        "exited_mask": exited_mask,
        "exited_stems": exited_stems,
        "test_labels": te_labels,
        "test_stems": te_stems,
        "ok_exit_pct": ok_exit_pct,
        "def_exit_pct": def_exit_pct,
        "all_exit_pct": all_exit_pct,
        "mnv3_params_m": mnv3_params_m,
        "mnv3_gflops": mnv3_gflops,
    }


def eval_detector_official(
    tag: str,
    weights_pt: Path,
    yaml_path: Path,
    dataset_dir: Path,
    train_imgsz: int,
    input_hw: tuple,
    test_labels: np.ndarray,
    test_stems: list,
    routing_info: dict = None,
    extra_params_m: float = 0.0,
    s1_gflops: float = None,
    is_independent_cascade: bool = False,
    eval_conf: float = 0.15,
    batch: int = 64,
):
    global _EXITED_STEMS
    model = YOLO(str(weights_pt))
    det_params_m = sum(p.numel() for p in model.model.parameters()) / 1e6
    total_params_m = det_params_m + extra_params_m

    model.model.to("cuda").eval()
    det_gflops = measure_gflops_safe(model.model, input_hw, device="cuda")

    use_ee = routing_info is not None
    _EXITED_STEMS = routing_info["exited_stems"] if use_ee else set()
    metrics = model.val(
        data=str(yaml_path),
        split="test",
        imgsz=train_imgsz,
        batch=batch,
        workers=4,
        device=0,
        validator=EEDetectionValidator,
        verbose=False,
    )
    _EXITED_STEMS = set()

    box_p = float(getattr(metrics.box, "mp", 0.0))
    box_r = float(getattr(metrics.box, "mr", 0.0))
    map50 = float(metrics.box.map50)
    map5095 = float(metrics.box.map)

    per_class = {}
    ap50_arr = getattr(metrics.box, "ap50", None)
    names_dict = getattr(metrics, "names", {})
    if ap50_arr is not None and len(ap50_arr) > 0:
        for cid, val in enumerate(ap50_arr):
            per_class[names_dict.get(cid, f"cls_{cid}")] = float(val)

    test_img_dir = dataset_dir / "images" / "test"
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

    is_def = test_labels == 1
    is_ok = test_labels == 0
    n_def = int(np.sum(is_def))
    n_ok = int(np.sum(is_ok))
    n_all = len(test_labels)

    s2_confs = np.array([stem_to_conf.get(s, 0.0) for s in test_stems], dtype=np.float32)
    s2_pred = s2_confs >= eval_conf

    if use_ee:
        exited_mask = routing_info["exited_mask"]
        final_pred = (~exited_mask) & s2_pred
        ok_exit = routing_info["ok_exit_pct"]
        def_exit = routing_info["def_exit_pct"]
        all_exit = routing_info["all_exit_pct"]
    else:
        final_pred = s2_pred
        ok_exit, def_exit, all_exit = 0.0, 0.0, 0.0

    ee_fn = int(np.sum(is_def & (~final_pred)))
    ee_fp = int(np.sum(is_ok & final_pred))
    ee_fnr = ee_fn / max(1, n_def) * 100.0
    ee_fpr = ee_fp / max(1, n_ok) * 100.0
    ee_acc = (n_all - ee_fn - ee_fp) / n_all * 100.0

    r_test = all_exit / 100.0
    r_y95 = (0.95 * ok_exit + 0.05 * def_exit) / 100.0
    if not use_ee:
        worst_gflops = det_gflops
        exp_gflops_test = det_gflops
        exp_gflops_y95 = det_gflops
    elif is_independent_cascade:
        worst_gflops = (s1_gflops + det_gflops) if (det_gflops > 0 and s1_gflops and s1_gflops > 0) else -1.0
        exp_gflops_test = (s1_gflops + (1.0 - r_test) * det_gflops) if worst_gflops > 0 else -1.0
        exp_gflops_y95 = (s1_gflops + (1.0 - r_y95) * det_gflops) if worst_gflops > 0 else -1.0
    else:
        worst_gflops = det_gflops
        exp_gflops_test = (r_test * s1_gflops + (1.0 - r_test) * det_gflops) if (det_gflops > 0 and s1_gflops and s1_gflops > 0) else -1.0
        exp_gflops_y95 = (r_y95 * s1_gflops + (1.0 - r_y95) * det_gflops) if (det_gflops > 0 and s1_gflops and s1_gflops > 0) else -1.0

    del model
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "tag": tag,
        "weights": str(weights_pt),
        "params_m": total_params_m,
        "s1_gflops": s1_gflops if s1_gflops is not None else det_gflops,
        "worst_gflops": worst_gflops,
        "exp_gflops_test": exp_gflops_test,
        "exp_gflops_y95": exp_gflops_y95,
        "P": box_p,
        "R": box_r,
        "map50": map50,
        "map5095": map5095,
        "per_class": per_class,
        "ok_exit": ok_exit,
        "all_exit": all_exit,
        "ee_fnr": ee_fnr,
        "ee_fpr": ee_fpr,
        "ee_acc": ee_acc,
    }


def format_sota_table(ds_tag: str, input_hw: tuple, rows: list, eval_conf: float = 0.15) -> str:
    lines = [
        "",
        "=" * 138,
        f"[PAPER SOTA TABLE] Horizontal Comparison on {ds_tag} (RectHW={input_hw}, conf={eval_conf:.2f}, alpha=1.0%)",
        "=" * 138,
        f"{'Method':<18} | {'Params':>7} | {'W-FLOP':>6} | {'E-FLOP':>6} | {'95%FLP':>6} | "
        f"{'P':>6} | {'R':>6} | {'mAP50':>6} | {'mAP95':>6} | {'OKExit':>6} | {'AllExt':>6} | "
        f"{'FNR%':>6} | {'FPR%':>6} | {'Acc%':>6}",
        "-" * 138,
    ]
    for r in rows:
        wf = f"{r['worst_gflops']:6.2f}" if r["worst_gflops"] > 0 else "   N/A"
        ef = f"{r['exp_gflops_test']:6.2f}" if r["exp_gflops_test"] > 0 else "   N/A"
        y95 = f"{r['exp_gflops_y95']:6.2f}" if r["exp_gflops_y95"] > 0 else "   N/A"
        lines.append(
            f"{r['tag']:<18} | {r['params_m']:6.3f}M | {wf} | {ef} | {y95} | "
            f"{r['P']:6.4f} | {r['R']:6.4f} | {r['map50']:6.4f} | {r['map5095']:6.4f} | "
            f"{r['ok_exit']:5.2f}% | {r['all_exit']:5.2f}% | "
            f"{r['ee_fnr']:5.2f}% | {r['ee_fpr']:5.2f}% | {r['ee_acc']:5.2f}%"
        )
    lines.append("-" * 138)
    lines.append("[Per-Class AP@0.5 Breakdown]")
    for r in rows:
        cls_str = ", ".join([f"{k}={v:.4f}" for k, v in r["per_class"].items()])
        lines.append(f"  {r['tag']:<18} : {cls_str}")
    lines.append("=" * 138 + "\n")
    return "\n".join(lines)


def run_dataset_sota(ds_cfg: dict, logger: ResultLogger, combined_blocks: dict):
    ds_tag = ds_cfg["ds_tag"]
    dataset_dir = ds_cfg["dataset_dir"]
    yaml_path = ds_cfg["yaml_path"]
    train_imgsz = ds_cfg["train_imgsz"]
    input_hw = ds_cfg["input_hw"]
    epochs = ds_cfg["epochs"]
    base_batch = ds_cfg["batch"]
    workers = ds_cfg["workers"]
    cache = ds_cfg["cache"]
    eval_conf = 0.15

    out_dir = ROOT / "result" / "sota_comparison" / ds_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.log("\n" + "=" * 138)
    logger.log(
        f"[Phase 4 SOTA Benchmark] {ds_tag} | imgsz={train_imgsz}, rect_hw={input_hw}, "
        f"epochs={epochs}, batch={base_batch}, cache={cache}"
    )
    logger.log("=" * 138)

    ours_routing = get_ours_gate_routing(
        baseline_pt=ds_cfg["m0_pt"],
        gate_ckpt_path=ds_cfg["gate_pt"],
        dataset_dir=dataset_dir,
        input_hw=input_hw,
        alpha=0.01,
    )
    test_labels = ours_routing["test_labels"]
    test_stems = ours_routing["test_stems"]
    ours_s1_gflops = measure_m4_stage1_gflops(ds_cfg["m0_pt"], ds_cfg["gate_pt"], input_hw)

    rows = []

    def _save_progress():
        tbl = format_sota_table(ds_tag, input_hw, rows, eval_conf=eval_conf)
        (out_dir / "sota_table.txt").write_text(tbl, encoding="utf-8")
        (out_dir / "sota_results.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
        combined_blocks[ds_tag] = tbl
        summary_path = ROOT / "result" / "sota_comparison" / "table_sota_summary.txt"
        summary_path.write_text("\n".join(combined_blocks.values()), encoding="utf-8")

    static_models = [
        ("YOLOv8n",  "yolov8n.pt",  base_batch),
        ("YOLOv10n", "yolov10n.pt", base_batch),
        ("YOLO11n",  "yolo11n.pt",  base_batch),
        ("YOLO26s",  "yolo26s.pt",  max(16, base_batch // 2)),
    ]

    for tag, ckpt_name, cur_batch in static_models:
        eval_cache = out_dir / f"eval_{tag}.json"
        if eval_cache.exists():
            r = json.loads(eval_cache.read_text(encoding="utf-8"))
            rows.append(r)
            logger.log(f"  [Resume] Loaded cached eval for {tag}: mAP50={r['map50']:.4f}, FNR={r['ee_fnr']:.2f}%")
            _save_progress()
            continue

        exp_dir = out_dir / tag
        done_flag = exp_dir / ".train_done"
        best_pt = exp_dir / "weights" / "best.pt"

        try:
            if not (done_flag.exists() and best_pt.exists()):
                logger.log(f"\n>>> Training {tag} ({ckpt_name}) on {ds_tag} (epochs={epochs}, batch={cur_batch})...")
                t0 = time.time()
                model = YOLO(ckpt_name)
                model.train(
                    data=str(yaml_path),
                    epochs=epochs,
                    imgsz=train_imgsz,
                    batch=cur_batch,
                    workers=workers,
                    cache=cache,
                    device=0,
                    project=str(out_dir),
                    name=tag,
                    exist_ok=True,
                    seed=42,
                )
                done_flag.write_text(f"completed in {(time.time() - t0)/60:.1f} min\n", encoding="utf-8")
                del model
                gc.collect()
                torch.cuda.empty_cache()
            else:
                logger.log(f"\n>>> [Resume] Skipping training for {tag}, evaluating {best_pt}...")

            r = eval_detector_official(
                tag=tag,
                weights_pt=best_pt,
                yaml_path=yaml_path,
                dataset_dir=dataset_dir,
                train_imgsz=train_imgsz,
                input_hw=input_hw,
                test_labels=test_labels,
                test_stems=test_stems,
                routing_info=None,
                eval_conf=eval_conf,
                batch=cur_batch,
            )
            eval_cache.write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
            rows.append(r)
            logger.log(
                f"  --> [{tag:<18}] Params={r['params_m']:.3f}M | GFLOPs={r['worst_gflops']:.2f} | "
                f"mAP50={r['map50']:.4f}, mAP95={r['map5095']:.4f} | FNR={r['ee_fnr']:.2f}%, FPR={r['ee_fpr']:.2f}%"
            )
            _save_progress()
        except Exception as e:
            logger.log(f"  [ERROR] {tag} failed ({e}), continuing remaining models...")
            gc.collect()
            torch.cuda.empty_cache()

    eval_m0_cache = out_dir / "eval_YOLO26n_Static.json"
    if eval_m0_cache.exists():
        r_m0 = json.loads(eval_m0_cache.read_text(encoding="utf-8"))
    else:
        logger.log(f"\n>>> Evaluating existing Static Baseline YOLO26n (M0)...")
        r_m0 = eval_detector_official(
            tag="YOLO26n (M0)",
            weights_pt=ds_cfg["m0_pt"],
            yaml_path=yaml_path,
            dataset_dir=dataset_dir,
            train_imgsz=train_imgsz,
            input_hw=input_hw,
            test_labels=test_labels,
            test_stems=test_stems,
            routing_info=None,
            eval_conf=eval_conf,
            batch=base_batch,
        )
        eval_m0_cache.write_text(json.dumps(r_m0, indent=2, ensure_ascii=False), encoding="utf-8")
    rows.append(r_m0)
    _save_progress()

    eval_cas_cache = out_dir / "eval_Cascade_MNv3.json"
    if eval_cas_cache.exists():
        r_cas = json.loads(eval_cas_cache.read_text(encoding="utf-8"))
        logger.log(f"  [Resume] Loaded cached eval for Cascade_MNv3+26n: mAP50={r_cas['map50']:.4f}")
    else:
        logger.log(f"\n>>> Running Independent Two-Stage Cascade Baseline (MobileNetV3-Small + YOLO26n)...")
        mnv3_routing = train_and_route_mobilenetv3_cascade(
            dataset_dir=dataset_dir,
            input_hw=input_hw,
            save_dir=out_dir / "Cascade_MNv3",
            epochs=ds_cfg["mnv3_epochs"],
            batch_size=ds_cfg["mnv3_batch"],
            logger=logger,
            alpha=0.01,
            lambda_fn=5.0,
        )
        r_cas = eval_detector_official(
            tag="Cascade_MNv3+26n",
            weights_pt=ds_cfg["m0_pt"],
            yaml_path=yaml_path,
            dataset_dir=dataset_dir,
            train_imgsz=train_imgsz,
            input_hw=input_hw,
            test_labels=test_labels,
            test_stems=test_stems,
            routing_info=mnv3_routing,
            extra_params_m=mnv3_routing["mnv3_params_m"],
            s1_gflops=mnv3_routing["mnv3_gflops"],
            is_independent_cascade=True,
            eval_conf=eval_conf,
            batch=base_batch,
        )
        eval_cas_cache.write_text(json.dumps(r_cas, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.log(
            f"  --> [Cascade_MNv3+26n  ] Params={r_cas['params_m']:.3f}M | "
            f"WorstGFLOP={r_cas['worst_gflops']:.2f}, ExpGFLOP={r_cas['exp_gflops_test']:.2f} | "
            f"mAP50={r_cas['map50']:.4f} | OKExit={r_cas['ok_exit']:.2f}%, FNR={r_cas['ee_fnr']:.2f}%"
        )
    rows.append(r_cas)
    _save_progress()

    eval_ours_cache = out_dir / "eval_Ours_M4.json"
    if eval_ours_cache.exists():
        r_ours = json.loads(eval_ours_cache.read_text(encoding="utf-8"))
    else:
        logger.log(f"\n>>> Evaluating Final Ours (YOLO26n-EE-Plus / M4) under identical E2E protocol...")
        r_ours = eval_detector_official(
            tag="Ours (M4)",
            weights_pt=ds_cfg["m4_pt"],
            yaml_path=yaml_path,
            dataset_dir=dataset_dir,
            train_imgsz=train_imgsz,
            input_hw=input_hw,
            test_labels=test_labels,
            test_stems=test_stems,
            routing_info=ours_routing,
            extra_params_m=0.0,
            s1_gflops=ours_s1_gflops,
            is_independent_cascade=False,
            eval_conf=eval_conf,
            batch=base_batch,
        )
        eval_ours_cache.write_text(json.dumps(r_ours, indent=2, ensure_ascii=False), encoding="utf-8")
    rows.append(r_ours)
    _save_progress()

    final_tbl = format_sota_table(ds_tag, input_hw, rows, eval_conf=eval_conf)
    logger.log(final_tbl)


def main():
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    global_log = ROOT / "result" / "logs" / f"phase4_sota_{ts}.txt"
    logger = ResultLogger(global_log)

    dataset_jobs = [
        {
            "ds_tag": "ksdd2_ee",
            "dataset_dir": ROOT / "datasets" / "ksdd2_ee",
            "yaml_path": ROOT / "datasets" / "ksdd2_ee" / "ksdd2_ee.yaml",
            "m0_pt": ROOT / "result" / "baseline" / "ksdd2_yolo26n_static" / "weights" / "best.pt",
            "gate_pt": ROOT / "result" / "ablation_gate" / "ksdd2_ee" / "G3b_HF_Mask_L5_best.pt",
            "m4_pt": ROOT / "result" / "ablation_A" / "ksdd2_ee" / "M4_+NWD_Ours" / "weights" / "best.pt",
            "train_imgsz": 640,
            "input_hw": (640, 256),
            "epochs": 100,
            "batch": 64,
            "workers": 8,
            "cache": "ram",
            "mnv3_epochs": 35,
            "mnv3_batch": 64,
        },
        {
            "ds_tag": "severstal_ee",
            "dataset_dir": ROOT / "datasets" / "severstal_ee",
            "yaml_path": ROOT / "datasets" / "severstal_ee" / "severstal_ee.yaml",
            "m0_pt": ROOT / "result" / "baseline" / "severstal_yolo26n_static" / "weights" / "best.pt",
            "gate_pt": ROOT / "result" / "ablation_gate" / "severstal_ee" / "G3b_HF_Mask_L5_best.pt",
            "m4_pt": ROOT / "result" / "ablation_A" / "severstal_ee_v5_final" / "M4_+NWD_Ours" / "weights" / "best.pt",
            "train_imgsz": 416,
            "input_hw": (288, 416),
            "epochs": 80,
            "batch": 128,
            "workers": 4,
            "cache": "disk",
            "mnv3_epochs": 15,
            "mnv3_batch": 256,
        },
    ]

    combined_blocks = {}
    try:
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        logger.log(f"Run Time : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.log(f"Device   : {gpu_name} | PyTorch {torch.__version__}")

        for ds_cfg in dataset_jobs:
            run_dataset_sota(ds_cfg, logger=logger, combined_blocks=combined_blocks)

        summary_path = ROOT / "result" / "sota_comparison" / "table_sota_summary.txt"
        logger.log(f"\n[Saved] Phase 4 SOTA comparison summary saved to: {summary_path}")
    finally:
        logger.close()
        print(f"\n[Done] Phase 4 full log saved to: {global_log}")


if __name__ == "__main__":
    main()
