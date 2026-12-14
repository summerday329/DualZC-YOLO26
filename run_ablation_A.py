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

from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ee_modules import HighFreqEarlyExitGate, inject_ee_modules


_CURRENT_INJECT_CFG = {
    "gate_ckpt_path": "",
    "use_ggfe": True,
    "use_asc": False,
}


class EETrainer(DetectionTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
        inject_ee_modules(
            model,
            gate_ckpt_path=_CURRENT_INJECT_CFG["gate_ckpt_path"],
            use_ggfe=_CURRENT_INJECT_CFG["use_ggfe"],
            use_asc=_CURRENT_INJECT_CFG["use_asc"],
        )
        return model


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


def calibrate_and_score_frozen_gate(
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
    stage1 = torch.nn.Sequential(*list(yolo_obj.model.model[:5])).to(device).eval()

    ckpt = torch.load(gate_ckpt_path, map_location=device, weights_only=False)
    gate = HighFreqEarlyExitGate(in_ch=128, mid_ch=48).to(device).eval()
    gate.load_state_dict(ckpt["gate_state_dict"])

    @torch.no_grad()
    def _score_imgs(imgs_u8: torch.Tensor, batch_size: int = 256):
        scores = []
        for i in range(0, imgs_u8.shape[0], batch_size):
            b = imgs_u8[i : i + batch_size].to(device, non_blocking=True).float().div_(255.0)
            with torch.amp.autocast("cuda"):
                f4 = stage1(b)
                logit, _ = gate(f4)
                p = torch.sigmoid(logit)
            scores.append(p.float().cpu().numpy())
        return np.concatenate(scores)

    cal_scores = _score_imgs(cal_pack["imgs"])
    cal_labels = cal_pack["labels"].numpy()
    test_scores = _score_imgs(test_pack["imgs"])
    test_labels = test_pack["labels"].numpy()
    test_stems = test_pack["stems"]

    def_scores = np.sort(cal_scores[cal_labels == 1])
    n_def = len(def_scores)
    idx = int(np.floor(alpha * (n_def + 1))) - 1
    tau = max(1e-6, float(def_scores[0]) * 0.95) if idx < 0 else float(def_scores[min(idx, n_def - 1)])

    exited_mask = test_scores < tau
    is_ok = test_labels == 0
    is_def = test_labels == 1
    ok_exit_pct = float(np.mean(exited_mask[is_ok])) * 100.0
    all_exit_pct = float(np.mean(exited_mask)) * 100.0

    del stage1, gate, cal_pack, test_pack
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "tau": tau,
        "exited_mask": exited_mask,
        "test_labels": test_labels,
        "test_stems": test_stems,
        "ok_exit_pct": ok_exit_pct,
        "all_exit_pct": all_exit_pct,
    }


def evaluate_model_full(
    tag: str,
    weights_pt: Path,
    yaml_path: Path,
    dataset_dir: Path,
    train_imgsz: int,
    input_hw: tuple,
    gate_info: dict,
    use_early_exit: bool,
    eval_conf: float = 0.15,
    batch: int = 64,
):
    model = YOLO(str(weights_pt))
    total_params = sum(p.numel() for p in model.model.parameters()) / 1e6

    metrics = model.val(
        data=str(yaml_path),
        split="test",
        imgsz=train_imgsz,
        batch=batch,
        workers=4,
        device=0,
        verbose=False,
    )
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

    s2_fn = int(np.sum(is_def & (~s2_pred)))
    s2_fp = int(np.sum(is_ok & s2_pred))
    s2_fnr = s2_fn / max(1, n_def) * 100.0
    s2_fpr = s2_fp / max(1, n_ok) * 100.0
    s2_acc = (n_all - s2_fn - s2_fp) / n_all * 100.0

    if use_early_exit:
        ee_pred = (~exited_mask) & s2_pred
        ee_fn = int(np.sum(is_def & (~ee_pred)))
        ee_fp = int(np.sum(is_ok & ee_pred))
        ee_fnr = ee_fn / max(1, n_def) * 100.0
        ee_fpr = ee_fp / max(1, n_ok) * 100.0
        ee_acc = (n_all - ee_fn - ee_fp) / n_all * 100.0
        ok_exit = gate_info["ok_exit_pct"]
        all_exit = gate_info["all_exit_pct"]
    else:
        ee_fnr, ee_fpr, ee_acc = s2_fnr, s2_fpr, s2_acc
        ok_exit, all_exit = 0.0, 0.0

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
        "s2_fnr": s2_fnr,
        "s2_fpr": s2_fpr,
        "s2_acc": s2_acc,
        "ee_fnr": ee_fnr,
        "ee_fpr": ee_fpr,
        "ee_acc": ee_acc,
        "ok_exit": ok_exit,
        "all_exit": all_exit,
    }


def run_dataset_ablation_A(
    ds_tag: str,
    yaml_path: Path,
    dataset_dir: Path,
    baseline_pt: Path,
    gate_ckpt_path: Path,
    train_imgsz: int,
    input_hw: tuple,
    epochs: int,
    batch: int,
    workers: int,
    cache,
    logger: ResultLogger,
    eval_conf: float = 0.15,
):
    project_dir = ROOT / "result" / "ablation_A" / ds_tag
    project_dir.mkdir(parents=True, exist_ok=True)

    logger.log("\n" + "=" * 116)
    logger.log(
        f"[Dataset Ablation A: Core Detection Improvement] {ds_tag} | "
        f"train_imgsz={train_imgsz}, rect_hw={input_hw}, epochs={epochs}, batch={batch}"
    )
    logger.log("=" * 116)

    gate_info = calibrate_and_score_frozen_gate(
        baseline_pt=baseline_pt,
        gate_ckpt_path=gate_ckpt_path,
        dataset_dir=dataset_dir,
        input_hw=input_hw,
        alpha=0.01,
    )
    logger.log(
        f"Frozen HF-EEG Gate (@alpha=1.0%): tau*={gate_info['tau']:.5f} | "
        f"OK_Exit={gate_info['ok_exit_pct']:.2f}% | All_Exit={gate_info['all_exit_pct']:.2f}%"
    )

    rows = []

    logger.log("\n[1/5] Evaluating M0 (Static YOLO26n) & M1 (M0 + HF-EEG)...")
    r_m0 = evaluate_model_full(
        tag="M0_Static",
        weights_pt=baseline_pt,
        yaml_path=yaml_path,
        dataset_dir=dataset_dir,
        train_imgsz=train_imgsz,
        input_hw=input_hw,
        gate_info=gate_info,
        use_early_exit=False,
        eval_conf=eval_conf,
        batch=batch,
    )
    rows.append(r_m0)

    r_m1 = dict(r_m0)
    r_m1["tag"] = "M1_+HF-EEG"
    r_m1_ee = evaluate_model_full(
        tag="M1_+HF-EEG",
        weights_pt=baseline_pt,
        yaml_path=yaml_path,
        dataset_dir=dataset_dir,
        train_imgsz=train_imgsz,
        input_hw=input_hw,
        gate_info=gate_info,
        use_early_exit=True,
        eval_conf=eval_conf,
        batch=batch,
    )
    r_m1_ee["params_m"] = r_m0["params_m"] + 0.02023
    rows.append(r_m1_ee)

    variants = [
        {"tag": "M2_+GGFE",    "use_ggfe": True, "use_asc": False, "nwdloss": False},
        {"tag": "M3_+ASC",     "use_ggfe": True, "use_asc": True,  "nwdloss": False},
        {"tag": "M4_+NWD_Ours","use_ggfe": True, "use_asc": True,  "nwdloss": True},
    ]

    for step_idx, v in enumerate(variants, start=3):
        v_tag = v["tag"]
        logger.log(
            f"\n[{step_idx}/5] Training {v_tag} "
            f"(GGFE={v['use_ggfe']}, ASC={v['use_asc']}, NWDLoss={v['nwdloss']})..."
        )
        _CURRENT_INJECT_CFG["gate_ckpt_path"] = str(gate_ckpt_path)
        _CURRENT_INJECT_CFG["use_ggfe"] = v["use_ggfe"]
        _CURRENT_INJECT_CFG["use_asc"] = v["use_asc"]

        overrides = dict(
            model=str(baseline_pt),
            data=str(yaml_path),
            epochs=epochs,
            imgsz=train_imgsz,
            batch=batch,
            workers=workers,
            cache=cache,
            device=0,
            optimizer="AdamW",
            lr0=0.0005,
            lrf=0.01,
            cos_lr=True,
            warmup_epochs=2.0,
            mosaic=0.5,
            close_mosaic=min(15, epochs // 3),
            nwdloss=v["nwdloss"],
            project=str(project_dir),
            name=v_tag,
            exist_ok=True,
            seed=42,
            patience=epochs,
        )

        trainer = EETrainer(overrides=overrides)
        trainer.train()

        best_pt = project_dir / v_tag / "weights" / "best.pt"
        del trainer
        gc.collect()
        torch.cuda.empty_cache()

        res_v = evaluate_model_full(
            tag=v_tag,
            weights_pt=best_pt,
            yaml_path=yaml_path,
            dataset_dir=dataset_dir,
            train_imgsz=train_imgsz,
            input_hw=input_hw,
            gate_info=gate_info,
            use_early_exit=True,
            eval_conf=eval_conf,
            batch=batch,
        )
        rows.append(res_v)

        logger.log(
            f"  --> [{v_tag}] Params={res_v['params_m']:.3f}M | "
            f"P={res_v['P']:.4f}, R={res_v['R']:.4f}, mAP50={res_v['map50']:.4f}, mAP50-95={res_v['map5095']:.4f} | "
            f"EE_FNR={res_v['ee_fnr']:.2f}%, EE_FPR={res_v['ee_fpr']:.2f}%, EE_Acc={res_v['ee_acc']:.2f}%"
        )

    lines = [
        "",
        "=" * 124,
        f"[PAPER TABLE A] Main Component Ablation on {ds_tag} (conf={eval_conf:.2f}, alpha=1.0%, tau*={gate_info['tau']:.5f})",
        "=" * 124,
        f"{'Model':<14} | {'Params':>7} | {'P':>6} | {'R':>6} | {'mAP50':>6} | {'mAP95':>6} | "
        f"{'d_mAP50':>7} | {'OK_Exit':>7} | {'AllExit':>7} | {'EE_FNR':>7} | {'EE_FPR':>7} | {'EE_Acc':>7}",
        "-" * 124,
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

    lines.append("-" * 124)
    lines.append("[Per-Class AP@0.5 Breakdown]")
    for r in rows:
        cls_str = ", ".join([f"{k}={v:.4f}" for k, v in r["per_class"].items()])
        lines.append(f"  {r['tag']:<14} : {cls_str}")
    lines.append("=" * 124 + "\n")

    table_block = "\n".join(lines)
    logger.log(table_block)
    (project_dir / "table_A_results.txt").write_text(table_block, encoding="utf-8")

    with open(project_dir / "table_A_results.json", "w", encoding="utf-8") as jf:
        json.dump(rows, jf, indent=2, ensure_ascii=False)

    return table_block


if __name__ == "__main__":
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    global_log = ROOT / "result" / "logs" / f"ablation_A_{ts}.txt"
    logger = ResultLogger(global_log)

    all_blocks = []
    try:
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        logger.log(f"Run Time : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.log(f"Device   : {gpu_name} | PyTorch {torch.__version__}")

        blk_ksdd2 = run_dataset_ablation_A(
            ds_tag="ksdd2_ee",
            yaml_path=ROOT / "datasets" / "ksdd2_ee" / "ksdd2_ee.yaml",
            dataset_dir=ROOT / "datasets" / "ksdd2_ee",
            baseline_pt=ROOT / "result" / "baseline" / "ksdd2_yolo26n_static" / "weights" / "best.pt",
            gate_ckpt_path=ROOT / "result" / "ablation_gate" / "ksdd2_ee" / "G3b_HF_Mask_L5_best.pt",
            train_imgsz=640,
            input_hw=(640, 256),
            epochs=50,
            batch=64,
            workers=8,
            cache="ram",
            logger=logger,
            eval_conf=0.15,
        )
        all_blocks.append(blk_ksdd2)

        blk_sev = run_dataset_ablation_A(
            ds_tag="severstal_ee",
            yaml_path=ROOT / "datasets" / "severstal_ee" / "severstal_ee.yaml",
            dataset_dir=ROOT / "datasets" / "severstal_ee",
            baseline_pt=ROOT / "result" / "baseline" / "severstal_yolo26n_static" / "weights" / "best.pt",
            gate_ckpt_path=ROOT / "result" / "ablation_gate" / "severstal_ee" / "G3b_HF_Mask_L5_best.pt",
            train_imgsz=416,
            input_hw=(288, 416),
            epochs=30,
            batch=128,
            workers=4,
            cache="disk",
            logger=logger,
            eval_conf=0.15,
        )
        all_blocks.append(blk_sev)

        summary_path = ROOT / "result" / "ablation_A" / "table_A_summary.txt"
        summary_path.write_text("\n".join(all_blocks), encoding="utf-8")
        logger.log(f"\n[Saved] Table A summary saved to: {summary_path}")
    finally:
        logger.close()
        print(f"\n[Done] Table A full log saved to: {global_log}")
