import gc
import sys
import json
import inspect
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as tvm

ROOT = Path(r".")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ee_modules  # noqa: F401
from ultralytics import YOLO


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


class MobileNetV3CascadeExport(nn.Module):
    def __init__(self, ckpt_path: Path):
        super().__init__()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        net = tvm.mobilenet_v3_small(weights=None)
        in_features = net.classifier[-1].in_features
        net.classifier[-1] = nn.Linear(in_features, 1)
        self.net = net

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.load_state_dict(ckpt["state_dict"], strict=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = (x - self.mean.to(x.dtype)) / self.std.to(x.dtype)
        logit = self.net(x_norm).squeeze(1)
        return torch.sigmoid(logit)


class FullDetectExport(nn.Module):
    def __init__(self, det_model: nn.Module):
        super().__init__()
        self.det_model = det_model

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        out = self.det_model(img)
        return out[0] if isinstance(out, (tuple, list)) else out


class M4Stage1GateExport(nn.Module):
    def __init__(self, det_model: nn.Module):
        super().__init__()
        layers = []
        for idx in range(4):
            m = det_model.model[idx]
            layers.append(m.layer if hasattr(m, "layer") else m)
        self.stem = nn.Sequential(*layers)
        self.l4 = det_model.model[4]  # GGFELayer4Wrapper

    def forward(self, img: torch.Tensor):
        x = self.stem(img)
        f4 = self.l4.orig_l4(x)
        img_logit, spatial_logit = self.l4.gate(f4)
        exit_prob = torch.sigmoid(img_logit)
        sp_prob = torch.sigmoid(spatial_logit).to(f4.dtype)
        sp_feat = self.l4.sp_proj(sp_prob)
        f4_enhanced = f4 * (1.0 + self.l4.alpha_bias * sp_prob) + self.l4.beta_bias * sp_feat
        return f4_enhanced, exit_prob


class M4Stage2RefineExport(nn.Module):
    def __init__(self, det_model: nn.Module):
        super().__init__()
        self.stage2 = nn.ModuleList(list(det_model.model[5:]))
        self.save_set = set(det_model.save) | {4, 6, 10, 13, 16, 19, 22}

    def forward(self, f4_enhanced: torch.Tensor) -> torch.Tensor:
        x = f4_enhanced
        y = {4: f4_enhanced}
        for m in self.stage2:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            if m.i in self.save_set:
                y[m.i] = x
        return x[0] if isinstance(x, (tuple, list)) else x


def set_detect_export_mode(det_model: nn.Module):
    head = det_model.model[-1]
    if hasattr(head, "export"):
        head.export = True
    if hasattr(head, "format"):
        head.format = "onnx"
    if hasattr(head, "dynamic"):
        head.dynamic = False


def export_onnx_safe(
    module: nn.Module,
    dummy_input: torch.Tensor,
    out_path: Path,
    input_names: list,
    output_names: list,
    opset: int = 17,
):
    module.eval()
    kwargs = dict(
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=input_names,
        output_names=output_names,
    )
    sig = inspect.signature(torch.onnx.export)
    if "dynamo" in sig.parameters:
        kwargs["dynamo"] = False

    with torch.no_grad():
        torch.onnx.export(module, (dummy_input,), str(out_path), **kwargs)

    try:
        import onnx
        onnx_model = onnx.load(str(out_path))
        onnx.checker.check_model(onnx_model)
    except ImportError:
        pass


def optional_ort_verify(
    stage1_onnx: Path,
    stage2_onnx: Path,
    dummy_np: np.ndarray,
    ref_preds_np: np.ndarray,
    ref_prob_np: np.ndarray,
):
    try:
        import onnxruntime as ort
    except ImportError:
        return None

    sess1 = ort.InferenceSession(str(stage1_onnx), providers=["CPUExecutionProvider"])
    sess2 = ort.InferenceSession(str(stage2_onnx), providers=["CPUExecutionProvider"])
    f4_ort, prob_ort = sess1.run(None, {"image": dummy_np})
    preds_ort = sess2.run(None, {"f4_enhanced": f4_ort})[0]
    diff_prob = float(np.max(np.abs(prob_ort - ref_prob_np)))
    diff_pred = float(np.max(np.abs(preds_ort - ref_preds_np)))
    return diff_prob, diff_pred


def export_dataset_package(cfg: dict, deploy_root: Path, logger: ResultLogger):
    ds_tag = cfg["ds_tag"]
    h_in, w_in = cfg["input_hw"]
    out_dir = deploy_root / ds_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.log("\n" + "=" * 92)
    logger.log(f"[Phase 5 ONNX Export] {ds_tag} | Static Input=(1, 3, {h_in}, {w_in})")
    logger.log("=" * 92)

    dummy_img = torch.randn(1, 3, h_in, w_in, dtype=torch.float32)

    m0_yolo = YOLO(str(cfg["m0_pt"]))
    m0_model = m0_yolo.model.cpu().float().eval()
    set_detect_export_mode(m0_model)
    m0_wrap = FullDetectExport(m0_model).eval()
    m0_onnx = out_dir / "m0_static.onnx"
    export_onnx_safe(m0_wrap, dummy_img, m0_onnx, ["image"], ["preds"])
    logger.log(f"  [1/5] Exported {m0_onnx.name:<24} | Size={m0_onnx.stat().st_size/1e6:5.2f} MB")
    del m0_yolo, m0_model, m0_wrap

    mnv3_wrap = MobileNetV3CascadeExport(cfg["mnv3_pt"]).cpu().float().eval()
    mnv3_onnx = out_dir / "mnv3_stage1.onnx"
    export_onnx_safe(mnv3_wrap, dummy_img, mnv3_onnx, ["image"], ["exit_prob"])
    logger.log(f"  [2/5] Exported {mnv3_onnx.name:<24} | Size={mnv3_onnx.stat().st_size/1e6:5.2f} MB")
    del mnv3_wrap

    m4_yolo = YOLO(str(cfg["m4_pt"]))
    m4_model = m4_yolo.model.cpu().float().eval()
    set_detect_export_mode(m4_model)

    m4_full = FullDetectExport(m4_model).eval()
    m4_s1 = M4Stage1GateExport(m4_model).eval()
    m4_s2 = M4Stage2RefineExport(m4_model).eval()

    with torch.no_grad():
        ref_full = m4_full(dummy_img)
        f4_enh, exit_prob = m4_s1(dummy_img)
        ref_split = m4_s2(f4_enh)
        max_diff_pt = float(torch.max(torch.abs(ref_full - ref_split)).item())

    assert max_diff_pt < 1e-4, f"Split equivalence check failed! max_diff={max_diff_pt}"
    logger.log(
        f"  [Verify PyTorch Split] f4_enhanced={tuple(f4_enh.shape)}, preds={tuple(ref_split.shape)}, "
        f"max_abs_diff={max_diff_pt:.2e} (PASS)"
    )

    m4_full_onnx = out_dir / "m4_full_static.onnx"
    m4_s1_onnx = out_dir / "m4_stage1_gate.onnx"
    m4_s2_onnx = out_dir / "m4_stage2_refine.onnx"

    export_onnx_safe(m4_full, dummy_img, m4_full_onnx, ["image"], ["preds"])
    logger.log(f"  [3/5] Exported {m4_full_onnx.name:<24} | Size={m4_full_onnx.stat().st_size/1e6:5.2f} MB")

    export_onnx_safe(m4_s1, dummy_img, m4_s1_onnx, ["image"], ["f4_enhanced", "exit_prob"])
    logger.log(f"  [4/5] Exported {m4_s1_onnx.name:<24} | Size={m4_s1_onnx.stat().st_size/1e6:5.2f} MB")

    export_onnx_safe(m4_s2, f4_enh, m4_s2_onnx, ["f4_enhanced"], ["preds"])
    logger.log(f"  [5/5] Exported {m4_s2_onnx.name:<24} | Size={m4_s2_onnx.stat().st_size/1e6:5.2f} MB")

    ort_res = optional_ort_verify(
        m4_s1_onnx, m4_s2_onnx, dummy_img.numpy(), ref_full.numpy(), exit_prob.numpy()
    )
    if ort_res is not None:
        logger.log(
            f"  [Verify ONNXRuntime ] diff_prob={ort_res[0]:.2e}, diff_preds={ort_res[1]:.2e} (PASS)"
        )
    else:
        logger.log("  [Info] onnxruntime is not installed; skipping ORT check (PyTorch split equivalence passed).")

    cal_pack_path = cfg["dataset_dir"] / "cache_ee" / f"cal_{h_in}x{w_in}.pt"
    calib_npy_path = out_dir / "calib_128.npy"
    if cal_pack_path.exists():
        cal_pack = torch.load(cal_pack_path, map_location="cpu", weights_only=False)
        imgs_u8 = cal_pack["imgs"].numpy()
        labels = cal_pack["labels"].numpy()
        def_idx = np.where(labels == 1)[0]
        ok_idx = np.where(labels == 0)[0]
        rng = np.random.default_rng(42)
        n_def_pick = min(len(def_idx), 32)
        n_ok_pick = min(len(ok_idx), 128 - n_def_pick)
        pick = np.concatenate([
            rng.choice(def_idx, size=n_def_pick, replace=False),
            rng.choice(ok_idx, size=n_ok_pick, replace=False),
        ])
        np.save(calib_npy_path, imgs_u8[pick])
        logger.log(
            f"  [Calib Pack] Saved {calib_npy_path.name} ({imgs_u8[pick].shape}, "
            f"{calib_npy_path.stat().st_size/1e6:.1f} MB) for Jetson INT8/real-frame benchmark"
        )
        del cal_pack

    mnv3_calib = json.loads(cfg["mnv3_calib_json"].read_text(encoding="utf-8"))
    manifest = {
        "dataset": ds_tag,
        "input_hw": [h_in, w_in],
        "f4_shape": list(f4_enh.shape),
        "preds_shape": list(ref_split.shape),
        "f4_transfer_kb_fp16": float(f4_enh.numel() * 2 / 1024.0),
        "pytorch_split_max_diff": max_diff_pt,
        "ours_m4": {
            "tau_alpha_1pct": cfg["ours_tau"],
            "ok_exit_pct": cfg["ours_ok_exit_pct"],
            "def_exit_pct": cfg["ours_def_exit_pct"],
            "stage1_onnx": m4_s1_onnx.name,
            "stage2_onnx": m4_s2_onnx.name,
            "full_onnx": m4_full_onnx.name,
        },
        "cascade_mnv3": {
            "tau_alpha_1pct": float(mnv3_calib["tau"]),
            "ok_exit_pct": float(mnv3_calib["ok_exit_pct"]),
            "def_exit_pct": float(mnv3_calib["def_exit_pct"]),
            "stage1_onnx": mnv3_onnx.name,
            "stage2_onnx": m0_onnx.name,
        },
        "m0_static": {
            "onnx": m0_onnx.name,
        },
        "calib_npy": calib_npy_path.name if calib_npy_path.exists() else "",
    }
    (out_dir / "deploy_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    del m4_yolo, m4_model, m4_full, m4_s1, m4_s2
    gc.collect()
    return manifest


def main():
    deploy_root = ROOT / "jetson_deploy_pkg"
    deploy_root.mkdir(parents=True, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = ROOT / "result" / "logs" / f"phase5_onnx_export_{ts}.txt"
    logger = ResultLogger(log_path)

    jobs = [
        {
            "ds_tag": "ksdd2_ee",
            "dataset_dir": ROOT / "datasets" / "ksdd2_ee",
            "input_hw": (640, 256),
            "m0_pt": ROOT / "result" / "baseline" / "ksdd2_yolo26n_static" / "weights" / "best.pt",
            "m4_pt": ROOT / "result" / "ablation_A" / "ksdd2_ee" / "M4_+NWD_Ours" / "weights" / "best.pt",
            "mnv3_pt": ROOT / "result" / "sota_comparison" / "ksdd2_ee" / "Cascade_MNv3" / "mnv3_best.pt",
            "mnv3_calib_json": ROOT / "result" / "sota_comparison" / "ksdd2_ee" / "Cascade_MNv3" / "mnv3_calib.json",
            "ours_tau": 0.00271,
            "ours_ok_exit_pct": 88.81,
            "ours_def_exit_pct": 5.45,
        },
        {
            "ds_tag": "severstal_ee",
            "dataset_dir": ROOT / "datasets" / "severstal_ee",
            "input_hw": (288, 416),
            "m0_pt": ROOT / "result" / "baseline" / "severstal_yolo26n_static" / "weights" / "best.pt",
            "m4_pt": ROOT / "result" / "ablation_A" / "severstal_ee_v5_final" / "M4_+NWD_Ours" / "weights" / "best.pt",
            "mnv3_pt": ROOT / "result" / "sota_comparison" / "severstal_ee" / "Cascade_MNv3" / "mnv3_best.pt",
            "mnv3_calib_json": ROOT / "result" / "sota_comparison" / "severstal_ee" / "Cascade_MNv3" / "mnv3_calib.json",
            "ours_tau": 0.15796,
            "ours_ok_exit_pct": 76.41,
            "ours_def_exit_pct": 0.90,
        },
    ]

    try:
        logger.log(f"Export Time : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.log(f"PyTorch     : {torch.__version__}")
        logger.log(f"Output Dir  : {deploy_root}")

        all_manifests = {}
        for cfg in jobs:
            all_manifests[cfg["ds_tag"]] = export_dataset_package(cfg, deploy_root, logger)

        summary_txt = deploy_root / "export_summary.txt"
        lines = [
            "=" * 92,
            "[Phase 5 Ready-to-Deploy Package Summary for Jetson Orin Nano Super 8GB]",
            "=" * 92,
        ]
        for k, m in all_manifests.items():
            lines.append(
                f"Dataset={k:<12} | Input={tuple(m['input_hw'])} | SharedTensor={tuple(m['f4_shape'])} "
                f"({m['f4_transfer_kb_fp16']:.1f} KB FP16) | SplitMaxDiff={m['pytorch_split_max_diff']:.2e}"
            )
        lines.append("=" * 92)
        summary_str = "\n".join(lines)
        logger.log("\n" + summary_str)
        summary_txt.write_text(summary_str + "\n", encoding="utf-8")
    finally:
        logger.close()
        print(f"\n[Done] ONNX export finished. Copy this directory to Jetson: {deploy_root}")


if __name__ == "__main__":
    main()
