import sys
from datetime import datetime
from pathlib import Path
import torch

ROOT = Path(r".")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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


def inspect_backbone_layers(weights_path: Path, logger: ResultLogger, imgsz: int = 640):
    logger.log("=" * 72)
    logger.log(f"[Backbone Structure] {weights_path.name} (Input: 1x3x{imgsz}x{imgsz})")
    logger.log("=" * 72)

    yolo_obj = YOLO(str(weights_path))
    model = yolo_obj.model
    model.eval()
    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    logger.log(f"Total Parameters: {total_params:.3f} M")

    x = torch.zeros(1, 3, imgsz, imgsz)
    y = []
    with torch.no_grad():
        for idx, m in enumerate(model.model):
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            y.append(x if m.i in model.save else None)
            if idx <= 10 and isinstance(x, torch.Tensor):
                stride = imgsz // x.shape[-1]
                logger.log(
                    f"Layer {idx:02d} | {m.__class__.__name__:<18} | "
                    f"Out Shape: {str(tuple(x.shape)):<22} | Stride: {stride}x"
                )
    logger.log("=" * 72 + "\n")


def evaluate_image_level_metrics(
    weights_path: Path,
    dataset_dir: Path,
    imgsz: int,
    batch: int = 64,
    conf_list=(0.15, 0.25, 0.35),
):
    model = YOLO(str(weights_path))
    test_img_dir = dataset_dir / "images" / "test"
    test_lbl_dir = dataset_dir / "labels" / "test"

    min_conf = min(conf_list)
    counts = {c: {"tp": 0, "fn": 0, "tn": 0, "fp": 0} for c in conf_list}

    results = model.predict(
        source=str(test_img_dir),
        imgsz=imgsz,
        conf=min_conf,
        batch=batch,
        device=0,
        stream=True,
        verbose=False,
    )
    for res in results:
        stem = Path(res.path).stem
        lbl_file = test_lbl_dir / f"{stem}.txt"
        has_gt = lbl_file.exists() and lbl_file.stat().st_size > 0
        max_conf = (
            float(res.boxes.conf.max().item())
            if (res.boxes is not None and len(res.boxes) > 0)
            else 0.0
        )

        for conf_thres in conf_list:
            has_pred = max_conf >= conf_thres
            stat = counts[conf_thres]
            if has_gt and has_pred:
                stat["tp"] += 1
            elif has_gt and not has_pred:
                stat["fn"] += 1
            elif not has_gt and has_pred:
                stat["fp"] += 1
            else:
                stat["tn"] += 1

    lines = []
    for conf_thres in conf_list:
        s = counts[conf_thres]
        tp, fn, tn, fp = s["tp"], s["fn"], s["tn"], s["fp"]
        fnr = fn / max(1, (tp + fn)) * 100.0
        fpr = fp / max(1, (tn + fp)) * 100.0
        acc = (tp + tn) / max(1, (tp + fn + tn + fp)) * 100.0
        lines.append(
            f"  conf={conf_thres:.2f} | TP={tp:4d}, FN={fn:4d}, TN={tn:4d}, FP={fp:4d} | "
            f"FNR={fnr:6.2f}%, FPR={fpr:6.2f}%, Acc={acc:6.2f}%"
        )
    return lines


def train_and_eval_baseline(
    name: str,
    yaml_path: Path,
    dataset_dir: Path,
    imgsz: int,
    logger: ResultLogger,
    epochs: int = 100,
    batch: int = 64,
    workers: int = 8,
    cache=False,
):
    weights = ROOT / "yolo26n.pt"
    project_dir = ROOT / "result" / "baseline"
    exp_dir = project_dir / name

    model = YOLO(str(weights))
    model.train(
        data=str(yaml_path),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        workers=workers,
        cache=cache,
        device=0,
        project=str(project_dir),
        name=name,
        exist_ok=True,
        seed=42,
    )

    best_pt = exp_dir / "weights" / "best.pt"
    best_model = YOLO(str(best_pt))

    metrics = best_model.val(
        data=str(yaml_path),
        split="test",
        imgsz=imgsz,
        batch=batch,
        workers=workers,
        device=0,
    )
    total_params = sum(p.numel() for p in best_model.model.parameters()) / 1e6

    img_metric_lines = evaluate_image_level_metrics(
        best_pt, dataset_dir, imgsz=imgsz, batch=batch
    )

    report_lines = [
        "=" * 72,
        f"[Experiment Summary] {name}",
        f"Timestamp : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Dataset   : {yaml_path}",
        f"Weights   : {best_pt}",
        f"Config    : imgsz={imgsz}, epochs={epochs}, batch={batch}, workers={workers}, cache={cache}, seed=42",
        f"Params    : {total_params:.3f} M",
        "-" * 72,
        "[Box-Level Metrics on Test Set]",
        f"  Precision    : {float(getattr(metrics.box, 'mp', 0.0)):.4f}",
        f"  Recall       : {float(getattr(metrics.box, 'mr', 0.0)):.4f}",
        f"  mAP@0.5      : {float(metrics.box.map50):.4f}",
        f"  mAP@0.5:0.95 : {float(metrics.box.map):.4f}",
    ]

    ap50_per_class = getattr(metrics.box, "ap50", None)
    names_dict = getattr(metrics, "names", {})
    if ap50_per_class is not None and len(ap50_per_class) > 0:
        report_lines.append("  Per-Class AP@0.5:")
        for cls_idx, ap_val in enumerate(ap50_per_class):
            cls_name = names_dict.get(cls_idx, f"class_{cls_idx}")
            report_lines.append(f"    - {cls_name}: {float(ap_val):.4f}")

    report_lines.append("-" * 72)
    report_lines.append("[Image-Level Metrics on Test Set]")
    report_lines.extend(img_metric_lines)
    report_lines.append("=" * 72 + "\n")

    summary_text = "\n".join(report_lines)
    logger.log(summary_text)
    (exp_dir / "eval_summary.txt").write_text(summary_text, encoding="utf-8")


if __name__ == "__main__":
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    global_log = ROOT / "result" / "logs" / f"baseline_{ts}.txt"
    logger = ResultLogger(global_log)

    try:
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        logger.log(f"Run Time : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.log(f"Device   : {gpu_name} | PyTorch {torch.__version__}\n")

        inspect_backbone_layers(ROOT / "yolo26n.pt", logger=logger, imgsz=640)

        train_and_eval_baseline(
            name="ksdd2_yolo26n_static",
            yaml_path=ROOT / "datasets" / "ksdd2_ee" / "ksdd2_ee.yaml",
            dataset_dir=ROOT / "datasets" / "ksdd2_ee",
            imgsz=640,
            logger=logger,
            epochs=100,
            batch=64,
            workers=8,
            cache="ram",
        )

        train_and_eval_baseline(
            name="severstal_yolo26n_static",
            yaml_path=ROOT / "datasets" / "severstal_ee" / "severstal_ee.yaml",
            dataset_dir=ROOT / "datasets" / "severstal_ee",
            imgsz=416,
            logger=logger,
            epochs=80,
            batch=128,
            workers=4,
            cache="disk",
        )
    finally:
        logger.close()
        print(f"\n[Done] All baseline results saved to: {global_log}")
