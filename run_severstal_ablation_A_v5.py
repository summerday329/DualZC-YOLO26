import gc
import sys
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

ROOT = Path(r".")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ee_modules  # noqa: F401
from ee_modules import HighFreqEarlyExitGate, inject_ee_modules
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator


_CURRENT_INJECT_CFG = {
    "gate_ckpt_path": "",
    "use_ggfe": True,
    "use_asc": False,
    "adapter_warmup_epochs": 2,
    "new_lr_mult": 5.0,
}

_EXITED_STEMS = set()


def _classify_param_role(param_name: str) -> str:
    if param_name.startswith(("model.0.", "model.1.", "model.2.", "model.3.")):
        return "frozen"
    if param_name.startswith(("model.4.orig_l4.", "model.4.gate.")):
        return "frozen"
    if param_name.startswith(("model.4.sp_proj.", "model.4.alpha_bias", "model.4.beta_bias")):
        return "new"
    for key in (".dw_h.", ".dw_v.", ".bn_dw.", ".pw.", ".gamma_bias"):
        if key in param_name:
            return "new"
    return "deep"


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


class EETrainerSGDv5(DetectionTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.add_callback("on_train_epoch_start", self._on_epoch_start_freeze_control)
        self.add_callback("on_train_batch_start", self._on_batch_start_bn_guard)

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
        inject_ee_modules(
            model,
            gate_ckpt_path=_CURRENT_INJECT_CFG["gate_ckpt_path"],
            use_ggfe=_CURRENT_INJECT_CFG["use_ggfe"],
            use_asc=_CURRENT_INJECT_CFG["use_asc"],
        )
        return model

    def _keep_stage1_frozen_eval(self):
        for idx in range(4):
            self.model.model[idx].eval()
        if hasattr(self.model.model[4], "orig_l4"):
            self.model.model[4].orig_l4.eval()
        if hasattr(self.model.model[4], "gate"):
            self.model.model[4].gate.eval()

    def _keep_deep_frozen_eval(self):
        for idx in range(5, len(self.model.model)):
            m = self.model.model[idx]
            if hasattr(m, "orig_layer"):
                m.orig_layer.eval()
            else:
                m.eval()

    def _on_epoch_start_freeze_control(self, trainer):
        warmup_ep = _CURRENT_INJECT_CFG["adapter_warmup_epochs"]
        is_deep_active = trainer.epoch >= warmup_ep
        for name, p in self.model.named_parameters():
            role = _classify_param_role(name)
            if role == "frozen":
                p.requires_grad = False
            elif role == "new":
                p.requires_grad = True
            else:
                p.requires_grad = is_deep_active

    def _on_batch_start_bn_guard(self, trainer):
        self._keep_stage1_frozen_eval()
        if trainer.epoch < _CURRENT_INJECT_CFG["adapter_warmup_epochs"]:
            self._keep_deep_frozen_eval()

    def build_optimizer(self, model, name="auto", lr=0.001, momentum=0.937, decay=5e-4, iterations=1e5):
        bn_types = tuple(v for k, v in torch.nn.__dict__.items() if "Norm" in k)
        g_deep_bn, g_deep_w, g_deep_b = [], [], []
        g_new_bn, g_new_w, g_new_b = [], [], []

        for m_name, module in model.named_modules():
            for p_name, p in module.named_parameters(recurse=False):
                full_name = f"{m_name}.{p_name}" if m_name else p_name
                role = _classify_param_role(full_name)
                if role == "frozen":
                    p.requires_grad = False
                    continue

                p.requires_grad = True
                is_bias = ("bias" in p_name)
                is_norm = isinstance(module, bn_types)

                if role == "new":
                    (g_new_b if is_bias else (g_new_bn if is_norm else g_new_w)).append(p)
                else:
                    (g_deep_b if is_bias else (g_deep_bn if is_norm else g_deep_w)).append(p)

        lr_base = lr
        lr_new = lr * _CURRENT_INJECT_CFG["new_lr_mult"]
        param_groups = [
            {"params": g_deep_bn, "lr": lr_base, "weight_decay": 0.0},
            {"params": g_deep_w,  "lr": lr_base, "weight_decay": decay},
            {"params": g_deep_b,  "lr": lr_base, "weight_decay": 0.0},
        ]
        if g_new_bn:
            param_groups.append({"params": g_new_bn, "lr": lr_new, "weight_decay": 0.0})
        if g_new_w:
            param_groups.append({"params": g_new_w,  "lr": lr_new, "weight_decay": decay})
        if g_new_b:
            param_groups.append({"params": g_new_b,  "lr": lr_new, "weight_decay": 0.0})

        optimizer = torch.optim.SGD(param_groups, lr=lr_base, momentum=momentum, nesterov=True)
        print(
            f"[EETrainerSGDv5] SGD(nesterov=True) | deep_lr={lr_base:.5f} "
            f"({len(g_deep_bn)}+{len(g_deep_w)}+{len(g_deep_b)}) | "
            f"new_lr={lr_new:.5f} ({len(g_new_bn)}+{len(g_new_w)}+{len(g_new_b)}) | decay={decay:.5f}"
        )
        return optimizer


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


def get_frozen_gate_routing(
    baseline_pt: Path,
    gate_ckpt_path: Path,
    dataset_dir: Path,
    input_hw: tuple = (288, 416),
    alpha: float = 0.01,
    device: str = "cuda",
):
    h_in, w_in = input_hw
    cache_root = dataset_dir / "cache_ee"
    cal_pack = torch.load(cache_root / f"cal_{h_in}x{w_in}.pt", map_location="cpu", weights_only=False)
    test_pack = torch.load(cache_root / f"test_{h_in}x{w_in}.pt", map_location="cpu", weights_only=False)

    yolo_obj = YOLO(str(baseline_pt))
    stage1 = torch.nn.Sequential(*list(yolo_obj.model.model[:5])).to(device).eval()

    ckpt = torch.load(gate_ckpt_path, map_location=device, weights_only=False)
    gate = HighFreqEarlyExitGate(in_ch=128, mid_ch=48).to(device).eval()
    gate.load_state_dict(ckpt["gate_state_dict"])

    @torch.no_grad()
    def _score(imgs_u8: torch.Tensor, batch_size: int = 256):
        out = []
        for i in range(0, imgs_u8.shape[0], batch_size):
            b = imgs_u8[i : i + batch_size].to(device, non_blocking=True).float().div_(255.0)
            with torch.amp.autocast("cuda"):
                f4 = stage1(b)
                logit, _ = gate(f4)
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
    all_exit_pct = float(np.mean(exited_mask)) * 100.0

    del stage1, gate, cal_pack, test_pack
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "tau": tau,
        "exited_mask": exited_mask,
        "exited_stems": exited_stems,
        "test_labels": test_labels,
        "test_stems": test_stems,
        "ok_exit_pct": ok_exit_pct,
        "all_exit_pct": all_exit_pct,
    }


def eval_one_official(
    tag: str,
    weights_pt: Path,
    yaml_path: Path,
    dataset_dir: Path,
    gate_info: dict,
    use_early_exit: bool,
    imgsz: int = 416,
    input_hw: tuple = (288, 416),
    eval_conf: float = 0.15,
    batch: int = 128,
):
    global _EXITED_STEMS
    model = YOLO(str(weights_pt))
    total_params = sum(p.numel() for p in model.model.parameters()) / 1e6

    _EXITED_STEMS = gate_info["exited_stems"] if use_early_exit else set()
    metrics = model.val(
        data=str(yaml_path),
        split="test",
        imgsz=imgsz,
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
    names_dict = getattr(metrics, "names", {0: "defect_1", 1: "defect_2", 2: "defect_3", 3: "defect_4"})
    if ap50_arr is not None and len(ap50_arr) > 0:
        for cid, val in enumerate(ap50_arr):
            per_class[names_dict.get(cid, f"defect_{cid + 1}")] = float(val)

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

    test_labels = gate_info["test_labels"]
    test_stems = gate_info["test_stems"]
    exited_mask = gate_info["exited_mask"]
    is_def = test_labels == 1
    is_ok = test_labels == 0
    n_def = int(np.sum(is_def))
    n_ok = int(np.sum(is_ok))
    n_all = len(test_labels)

    s2_confs = np.array([stem_to_conf.get(s, 0.0) for s in test_stems], dtype=np.float32)
    s2_pred = s2_confs >= eval_conf
    final_pred = ((~exited_mask) & s2_pred) if use_early_exit else s2_pred

    ee_fn = int(np.sum(is_def & (~final_pred)))
    ee_fp = int(np.sum(is_ok & final_pred))
    ee_fnr = ee_fn / max(1, n_def) * 100.0
    ee_fpr = ee_fp / max(1, n_ok) * 100.0
    ee_acc = (n_all - ee_fn - ee_fp) / n_all * 100.0

    del model
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "tag": tag,
        "weights": str(weights_pt),
        "params_m": total_params,
        "P": box_p,
        "R": box_r,
        "map50": map50,
        "map5095": map5095,
        "per_class": per_class,
        "ee_fnr": ee_fnr,
        "ee_fpr": ee_fpr,
        "ee_acc": ee_acc,
        "ok_exit": gate_info["ok_exit_pct"] if use_early_exit else 0.0,
        "all_exit": gate_info["all_exit_pct"] if use_early_exit else 0.0,
    }


def main():
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    global_log = ROOT / "result" / "logs" / f"ablation_A_severstal_v5_{ts}.txt"
    logger = ResultLogger(global_log)

    ds_tag = "severstal_ee"
    dataset_dir = ROOT / "datasets" / "severstal_ee"
    yaml_path = dataset_dir / "severstal_ee.yaml"
    baseline_pt = ROOT / "result" / "baseline" / "severstal_yolo26n_static" / "weights" / "best.pt"
    gate_ckpt_path = ROOT / "result" / "ablation_gate" / "severstal_ee" / "G3b_HF_Mask_L5_best.pt"
    project_dir = ROOT / "result" / "ablation_A" / "severstal_ee_v5_final"
    project_dir.mkdir(parents=True, exist_ok=True)

    train_imgsz = 416
    input_hw = (288, 416)
    epochs = 25
    batch = 128
    eval_conf = 0.15

    try:
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        logger.log(f"Run Time : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.log(f"Device   : {gpu_name} | PyTorch {torch.__version__}")
        logger.log("=" * 126)
        logger.log(
            "[Severstal Table A - v5 Option A: Full Data + Mosaic=1.0 + Gentle SGD Diff-LR + True-BN Adapter Warmup] "
            "deep_lr=0.001, new_lr=0.005, erasing=0.0, M4 iou_ratio=0.9"
        )
        logger.log("=" * 126)

        gate_info = get_frozen_gate_routing(baseline_pt, gate_ckpt_path, dataset_dir, input_hw, alpha=0.01)
        logger.log(
            f"Frozen HF-EEG Gate (@alpha=1.0%): tau*={gate_info['tau']:.5f} | "
            f"OK_Exit={gate_info['ok_exit_pct']:.2f}% | All_Exit={gate_info['all_exit_pct']:.2f}%"
        )

        prev_official_json = ROOT / "result" / "ablation_A" / "severstal_ee_grss_v4" / "table_A_official_results.json"
        if prev_official_json.exists():
            prev_rows = json.loads(prev_official_json.read_text(encoding="utf-8"))
            rows = [r for r in prev_rows if r["tag"] in ("M0_Static", "M1_+HF-EEG")]
            logger.log("Reused verified official E2E M0_Static & M1_+HF-EEG metrics.")
        else:
            r_m0 = eval_one_official("M0_Static", baseline_pt, yaml_path, dataset_dir, gate_info, False, train_imgsz, input_hw, eval_conf, batch)
            r_m1 = eval_one_official("M1_+HF-EEG", baseline_pt, yaml_path, dataset_dir, gate_info, True, train_imgsz, input_hw, eval_conf, batch)
            r_m1["params_m"] = r_m0["params_m"] + 0.02023
            rows = [r_m0, r_m1]

        variants = [
            {"tag": "M2_+GGFE",     "use_ggfe": True, "use_asc": False, "nwdloss": False, "iou_ratio": 0.9},
            {"tag": "M3_+ASC",      "use_ggfe": True, "use_asc": True,  "nwdloss": False, "iou_ratio": 0.9},
            {"tag": "M4_+NWD_Ours", "use_ggfe": True, "use_asc": True,  "nwdloss": True,  "iou_ratio": 0.9},
        ]

        for idx, v in enumerate(variants, start=1):
            v_tag = v["tag"]
            logger.log(
                f"\n[{idx}/3] Training {v_tag} "
                f"(GGFE={v['use_ggfe']}, ASC={v['use_asc']}, NWDLoss={v['nwdloss']}, iou_ratio={v['iou_ratio']})..."
            )
            _CURRENT_INJECT_CFG["gate_ckpt_path"] = str(gate_ckpt_path)
            _CURRENT_INJECT_CFG["use_ggfe"] = v["use_ggfe"]
            _CURRENT_INJECT_CFG["use_asc"] = v["use_asc"]
            _CURRENT_INJECT_CFG["adapter_warmup_epochs"] = 2
            _CURRENT_INJECT_CFG["new_lr_mult"] = 5.0

            overrides = dict(
                model=str(baseline_pt),
                data=str(yaml_path),
                epochs=epochs,
                imgsz=train_imgsz,
                batch=batch,
                nbs=batch,
                workers=4,
                cache="disk",
                device=0,
                optimizer="SGD",
                lr0=0.001,
                lrf=0.05,
                momentum=0.937,
                weight_decay=0.0005,
                cos_lr=True,
                warmup_epochs=2.0,
                warmup_bias_lr=0.001,
                mosaic=1.0,
                close_mosaic=8,
                erasing=0.0,
                fliplr=0.5,
                flipud=0.0,
                scale=0.5,
                translate=0.1,
                nwdloss=v["nwdloss"],
                iou_ratio=v["iou_ratio"],
                project=str(project_dir),
                name=v_tag,
                exist_ok=True,
                seed=42,
                patience=epochs,
            )

            trainer = EETrainerSGDv5(overrides=overrides)
            trainer.train()

            best_pt = project_dir / v_tag / "weights" / "best.pt"
            del trainer
            gc.collect()
            torch.cuda.empty_cache()

            res_v = eval_one_official(
                tag=v_tag,
                weights_pt=best_pt,
                yaml_path=yaml_path,
                dataset_dir=dataset_dir,
                gate_info=gate_info,
                use_early_exit=True,
                imgsz=train_imgsz,
                input_hw=input_hw,
                eval_conf=eval_conf,
                batch=batch,
            )
            rows.append(res_v)

            logger.log(
                f"  --> [{v_tag:<12}] Params={res_v['params_m']:.3f}M | "
                f"P={res_v['P']:.4f}, R={res_v['R']:.4f}, mAP50={res_v['map50']:.4f}, mAP95={res_v['map5095']:.4f} | "
                f"EE_FNR={res_v['ee_fnr']:.2f}%, EE_FPR={res_v['ee_fpr']:.2f}%, EE_Acc={res_v['ee_acc']:.2f}%"
            )

        lines = [
            "",
            "=" * 126,
            f"[PAPER TABLE A - v5 FINAL OFFICIAL E2E] Main Component Ablation on {ds_tag} (conf={eval_conf:.2f}, alpha=1.0%, tau*={gate_info['tau']:.5f})",
            "=" * 126,
            f"{'Model':<14} | {'Params':>7} | {'P':>6} | {'R':>6} | {'mAP50':>6} | {'mAP95':>6} | "
            f"{'d_mAP50':>7} | {'OK_Exit':>7} | {'AllExit':>7} | {'EE_FNR':>7} | {'EE_FPR':>7} | {'EE_Acc':>7}",
            "-" * 126,
        ]
        base_map50 = rows[0]["map50"]
        for r in rows:
            dm50 = (r["map50"] - base_map50) * 100.0
            lines.append(
                f"{r['tag']:<14} | {r['params_m']:6.3f}M | {r['P']:6.4f} | {r['R']:6.4f} | "
                f"{r['map50']:6.4f} | {r['map5095']:6.4f} | {dm50:+6.2f}% | "
                f"{r['ok_exit']:6.2f}% | {r['all_exit']:6.2f}% | "
                f"{r['ee_fnr']:6.2f}% | {r['ee_fpr']:6.2f}% | {r['ee_acc']:6.2f}%"
            )

        lines.append("-" * 126)
        lines.append("[Per-Class Official E2E AP@0.5 Breakdown]")
        for r in rows:
            cls_str = ", ".join([f"{k}={v:.4f}" for k, v in r["per_class"].items()])
            lines.append(f"  {r['tag']:<14} : {cls_str}")
        lines.append("=" * 126 + "\n")

        sev_table = "\n".join(lines)
        logger.log(sev_table)
        (project_dir / "table_A_official_results.txt").write_text(sev_table, encoding="utf-8")
        (project_dir / "table_A_official_results.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

        ksdd2_txt = ROOT / "result" / "ablation_A" / "ksdd2_ee" / "table_A_results.txt"
        combined = (ksdd2_txt.read_text(encoding="utf-8") if ksdd2_txt.exists() else "") + "\n" + sev_table
        out_summary = ROOT / "result" / "ablation_A" / "table_A_summary_v5_final.txt"
        out_summary.write_text(combined, encoding="utf-8")
        logger.log(f"[Saved] Final Table A summary saved to: {out_summary}")
    finally:
        logger.close()
        print(f"\n[Done] Log saved to: {global_log}")


if __name__ == "__main__":
    main()
