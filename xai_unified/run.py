import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
import subprocess


VALID_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# Directorio raíz del proyecto (donde reside este run.py).
# Todas las rutas por defecto son relativas a este directorio,
# de modo que el script funciona independientemente del CWD.
_ROOT = Path(__file__).resolve().parent
XAI_ROOT = _ROOT
RESULTS = _ROOT / "results"


def _add_src_to_path() -> Path:
    src_dir = Path(__file__).resolve().parent / "src"
    sys.path.insert(0, str(src_dir))
    existing = os.environ.get("PYTHONPATH", "")
    os.environ["PYTHONPATH"] = str(src_dir) + (os.pathsep + existing if existing else "")
    return src_dir


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _collect_input_images(input_path: Path):
    if input_path.is_dir():
        return [
            path
            for path in sorted(input_path.iterdir())
            if path.is_file() and path.suffix.lower() in VALID_IMAGE_SUFFIXES
        ]
    return [input_path]


def _prepare_output_dirs(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    directories = {
        "root": root,
        "bounding_boxes": root / "bounding_boxes",
        "heatmaps": root / "heatmaps",
        "metrics": root / "metrics",
        "combined": root / "combined",
        "arrays": root / "arrays",
        "unified_jpg": root / "unified_jpg",
    }
    for key, path in directories.items():
        if key != "root":
            path.mkdir(parents=True, exist_ok=True)
    return directories


def _run_cmd(cmd: list[str]) -> tuple[int, float]:
    t0 = time.perf_counter()

    proc = subprocess.run(
        cmd,
        cwd=str(XAI_ROOT),
        text=True,
        capture_output=True,
    )

    elapsed = time.perf_counter() - t0

    if proc.returncode != 0:
        print("\n[COMANDO FALLIDO]")
        print(" ".join(cmd))

        print("\n[STDOUT]")
        print(proc.stdout if proc.stdout else "(vacío)")

        print("\n[STDERR]")
        print(proc.stderr if proc.stderr else "(vacío)")

    return proc.returncode, elapsed


def _debug_drise_outputs(results_subdir: str = "drise") -> None:
    print(f"\n[DEBUG results/{results_subdir}]")

    for sub in [
        "heatmaps",
        "bounding_boxes",
        "combined",
        "metrics",
        "arrays",
        "unified_jpg",
        "cache",
    ]:
        p = RESULTS / results_subdir / sub

        if not p.exists():
            print(f" - {sub}: NO EXISTE")
            continue

        files = sorted(f for f in p.rglob("*") if f.is_file())
        print(f" - {sub}: {len(files)} archivos")

        for f in files[:10]:
            print(f"     {f.relative_to(RESULTS / results_subdir)}")


def _run_drise(args: argparse.Namespace, src_dir: Path, results_subdir: str = "drise") -> None:
    script = src_dir / "drise" / "scripts" / "drise_yolov8_alldetections.py"
    data_dir = Path(args.input) if args.input else (_ROOT / "data" / "images" / "use_case")
    data_dir_arg = str(data_dir) + (os.sep if data_dir.is_dir() else "")
    model_path = Path(args.weights) if args.weights else (_ROOT / "data" / "images" / "use_case" / "models" / "best.pt")
    output_dirs = _prepare_output_dirs(_ROOT / "results" / results_subdir)
    mask_dir = output_dirs["root"] / "cache" / "masks"
    mask_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        str(script),
        "--model_path", str(model_path),
        "--datadir", data_dir_arg,
        "--labels_dir", data_dir_arg,
        "--saliency_map_dir", str(output_dirs["heatmaps"]) + os.sep,
        "--bounding_boxes_dir", str(output_dirs["bounding_boxes"]) + os.sep,
        "--metrics_dir", str(output_dirs["metrics"]) + os.sep,
        "--combined_dir", str(output_dirs["combined"]) + os.sep,
        "--maskdir", str(mask_dir) + os.sep,
        "--arrays_dir", str(output_dirs["arrays"]) + os.sep,
        "--unified_dir", str(output_dirs["unified_jpg"]) + os.sep,
        "--device", args.device,
        "--model_device", args.model_device,
        "--gpu_batch", str(args.gpu_batch),
        "--height", str(args.height),
        "--width", str(args.width),
        "--conf_thre", str(args.conf_thre),
        "--mask_type", args.mask_type,
        "--N", str(args.N),
        "--p1", str(args.p1),
        "--resolution", str(args.resolution),
        "--window_size", str(args.window_size),
        "--num_levels", str(args.num_levels),
        "--target_classes", args.target_classes,
    ]
    if args.load_masks:
        cmd.append("--load_masks")

    rc, elapsed = _run_cmd(cmd)

    _debug_drise_outputs(results_subdir)

    if rc != 0:
        print(f" [ERROR] returncode={rc}. No se guarda en Drive.")
        raise SystemExit(rc)


def _apply_class_policy(items):
    """items: iterable de dicts con 'class_id' y 'confidence'.
    Política: top 1 dog (16) + top 1 person (0) + top 2 cars (2),
    ordenados dog, person, cars-desc. Otras clases se descartan."""
    by_class = {}
    for it in items:
        by_class.setdefault(it["class_id"], []).append(it)
    kept = []
    for cid in (16, 0):
        if cid in by_class:
            kept.append(max(by_class[cid], key=lambda d: d["confidence"]))
    if 2 in by_class:
        kept.extend(sorted(by_class[2], key=lambda d: d["confidence"], reverse=True)[:2])
    return kept


def _build_cam_input_tensor(image_path: Path, device):
    """Reproduce el preprocesado de YOLOv8_Explainer.explain_image para que
    el tensor sea consistente con el grayscale_cam (misma shape H x W tras
    letterbox)."""
    import cv2
    import numpy as _np
    import torch as _torch

    # Importes locales para no exigir el modulo si no se usa deletion.
    sys.path.insert(0, str(src_dir_global))
    from gradcampp.YOLOv8_Explainer.utils import letterbox  # noqa: E402

    img = cv2.imread(str(image_path))
    img = letterbox(img)[0]
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = _np.float32(img) / 255.0
    tensor = (
        _torch.from_numpy(_np.transpose(img, axes=[2, 0, 1]))
        .unsqueeze(0)
        .to(device)
    )
    return tensor


def _compute_cam_deletion(cam, image_path: Path, grayscale_cam, target_class_ids,
                          detections, deletion_steps: int, deletion_fill: str,
                          device, weights_path: Path) -> dict:
    """Calcula deletion (CausalMetric) por clase objetivo detectada y agrega.

    No usa el fallback aleatorio para heatmaps todo cero (allow_random_if_zero=False).
    Devuelve un dict listo para insertar en el JSON CAM como 'deletion_metrics'.
    """
    import numpy as _np
    import torch as _torch

    from drise.metrics.deletion import CausalMetric, ZeroExplanationError

    out = {
        "status": "not_computed",
        "mode": "del",
        "aggregation": "mean_over_target_classes",
        "target_classes": sorted(int(c) for c in target_class_ids),
        "computed_classes": [],
        "score_definition": "max_confidence_per_target_class",
        "bbox_filtering": False,
        "deletion_steps_requested": int(deletion_steps),
        "deletion_fill": deletion_fill,
        "per_class": {},
        "computed_at": datetime.now().isoformat(timespec="seconds"),
    }

    if grayscale_cam is None or _np.size(grayscale_cam) == 0:
        out["reason"] = "empty_heatmap"
        return out
    if not _np.isfinite(grayscale_cam).all():
        out["reason"] = "heatmap_contains_nan_or_inf"
        return out
    if _np.all(grayscale_cam == 0):
        out["reason"] = "zero_heatmap"
        return out

    # Clases objetivo realmente detectadas
    detected_class_ids = sorted({
        int(d["class_id"]) for d in detections
        if int(d.get("class_id", -1)) in set(int(c) for c in target_class_ids)
    })
    if not detected_class_ids:
        out["reason"] = "no_target_class_detected"
        return out

    try:
        tensor = _build_cam_input_tensor(image_path, device)
    except Exception as exc:
        out["reason"] = f"image_tensor_error:{type(exc).__name__}"
        return out

    _, _, h_t, w_t = tensor.shape
    h_e, w_e = grayscale_cam.shape[-2], grayscale_cam.shape[-1]
    if (h_t, w_t) != (h_e, w_e):
        out["reason"] = f"shape_mismatch tensor={h_t}x{w_t} heatmap={h_e}x{w_e}"
        return out

    out["step_pixels"] = max(1, (h_t * w_t) // max(1, int(deletion_steps)))

    # Substrate function segun deletion_fill
    if deletion_fill == "mean":
        def substrate_fn(x):
            return _torch.zeros_like(x) + x.mean(dim=(2, 3), keepdim=True)
    else:
        substrate_fn = _torch.zeros_like

    # CausalMetric necesita un wrapper que acepte (tensor, verbose=False) y
    # devuelva Results de ultralytics. cam.model es el BaseModel de bajo nivel
    # cargado por YOLOv8_Explainer y no expone esa API; usamos YOLO() del
    # paquete ultralytics, igual que hace D-RISE en multiple_metrics.py.
    from ultralytics import YOLO
    yolo_for_deletion = YOLO(str(weights_path))
    yolo_for_deletion.to(device)

    metric = CausalMetric(
        height=h_t, width=w_t,
        model=yolo_for_deletion, mode='del',
        step=out["step_pixels"],
        device=str(device),
        substrate_fn=substrate_fn,
    )

    from drise.metrics.utils import auc as _auc

    per_class_scores = []
    for cid in detected_class_ids:
        entry = {
            "class_name": next(
                (d.get("class_name") for d in detections if int(d.get("class_id", -1)) == cid),
                str(cid),
            ),
            "status": "not_computed",
        }
        try:
            scores, auc_raw = metric.single_run(
                img_tensor=tensor,
                explanation=_np.asarray(grayscale_cam),
                target_class_index=cid,
                verbose=0,
                target_bbox=None,
                allow_random_if_zero=False,
            )
        except ZeroExplanationError:
            entry["status"] = "not_computed"
            entry["reason"] = "zero_heatmap"
            out["per_class"][str(cid)] = entry
            continue
        except Exception as exc:
            entry["status"] = "not_computed"
            entry["reason"] = f"deletion_error:{type(exc).__name__}"
            out["per_class"][str(cid)] = entry
            continue

        scores = _np.asarray(scores, dtype=_np.float64)
        initial = float(scores[0]) if scores.size > 0 else 0.0
        final = float(scores[-1]) if scores.size > 0 else 0.0
        if initial <= 0.0:
            entry["status"] = "not_computed"
            entry["reason"] = "zero_initial_score"
            entry["initial_score"] = initial
            entry["final_score"] = final
            entry["curve_raw"] = [float(v) for v in scores.tolist()]
            entry["auc_raw"] = float(auc_raw) if _np.isfinite(auc_raw) else None
            out["per_class"][str(cid)] = entry
            continue

        curve_norm = scores / initial
        deletion_auc = float(_auc(curve_norm))
        entry.update({
            "status": "computed",
            "initial_score": initial,
            "final_score": final,
            "curve_raw": [float(v) for v in scores.tolist()],
            "curve_normalized": [float(v) for v in curve_norm.tolist()],
            "auc_raw": float(auc_raw),
            "deletion_auc": deletion_auc,
            "deletion_score": deletion_auc,
        })
        out["per_class"][str(cid)] = entry
        per_class_scores.append(deletion_auc)

    if per_class_scores:
        agg = float(_np.mean(per_class_scores))
        out["status"] = "computed"
        out["computed_classes"] = sorted(
            int(k) for k, v in out["per_class"].items() if v.get("status") == "computed"
        )
        out["deletion_score"] = agg
        out["deletion_auc"] = agg
    else:
        out["deletion_score"] = None
        out["deletion_auc"] = None
        out.setdefault("reason", "no_class_could_be_computed")

    return out


# Cache del src_dir para los helpers de deletion.
src_dir_global: Path = Path(__file__).resolve().parent / "src"


def _run_gradcampp(args: argparse.Namespace, src_dir: Path) -> None:
    from gradcampp.YOLOv8_Explainer import yolov8_heatmap

    weights = Path(args.weights) if args.weights else (_ROOT / "data" / "images" / "use_case" / "models" / "best.pt")
    input_path = Path(args.input) if args.input else (_ROOT / "data" / "images" / "use_case" / "00901.jpg")
    output_dirs = _prepare_output_dirs(_ROOT / "results" / "gradcampp")

    layers = [int(x) for x in args.cam_layers.split(",") if x.strip()]
    input_images = _collect_input_images(input_path)

    try:
        import torch
        device = torch.device(args.device) if isinstance(args.device, str) else args.device
    except Exception:
        device = args.device

    cam = yolov8_heatmap(
        weight=str(weights),
        device=device,
        method=args.cam_method,
        layer=layers,
        conf_threshold=args.cam_conf_threshold,
        ratio=args.cam_ratio,
        show_box=args.cam_show_box,
        renormalize=args.cam_renormalize,
    )

    cam_tag = args.cam_tag or args.cam_method
    no_timestamp = args.no_timestamp
    ext = f".{args.output_format}"
    single_layer = len(layers) == 1
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    layers_tag = "-".join(str(x) for x in layers)

    import time as _time
    import numpy as np
    import cv2
    from PIL import Image as _Image

    for idx, image_path in enumerate(input_images):
        _t0 = _time.perf_counter()
        result = cam.explain_image(str(image_path))
        execution_time = _time.perf_counter() - _t0

        if result is None:
            continue

        if no_timestamp and single_layer:
            base_name = f"{image_path.stem}_{cam_tag}_layer_{layers[0]}"
        elif no_timestamp:
            base_name = f"{image_path.stem}_{cam_tag}_layers-{layers_tag}"
        elif input_path.is_dir():
            base_name = f"gradcampp_{cam_tag}_layers-{layers_tag}_{timestamp}_{idx:04d}"
        else:
            base_name = f"{image_path.stem}_{cam_tag}_layers-{layers_tag}_{timestamp}"

        heatmap_path = output_dirs["heatmaps"] / f"{base_name}_saliency{ext}"
        bbox_path = output_dirs["bounding_boxes"] / f"{base_name}_boxes{ext}"
        combined_path = output_dirs["combined"] / f"{base_name}_combined{ext}"
        arrays_path = output_dirs["arrays"] / f"{base_name}.npy"
        metrics_path = output_dirs["metrics"] / f"{base_name}.json"

        result["heatmap_image"].save(heatmap_path)

        # Pre-filtros opcionales (se respetan si el usuario los pasa)
        all_dets = list(result["metrics"]["detections"])
        n_before = len(all_dets)
        pre = all_dets
        if args.classes:
            class_filter = {int(c.strip()) for c in args.classes.split(",") if c.strip()}
            pre = [d for d in pre if d["class_id"] in class_filter]
        # Política fija: top1 dog + top1 person + top2 cars
        dets = _apply_class_policy(pre)
        if args.max_det is not None:
            dets = dets[:args.max_det]
        result["metrics"]["detections"] = dets

        summary = ", ".join(f"{d.get('class_name', d['class_id'])}@{d['confidence']:.2f}" for d in dets)
        print(f"[CAM] {image_path.stem}: {n_before} dets -> {len(dets)} kept ({summary})")

        # Redibujar bounding_boxes con la lista filtrada
        bbox_arr = np.array(result["bounding_boxes_image"].convert("RGB"))
        # Recuperar imagen original (sin cajas) a partir del heatmap_image dimensiones
        # En su lugar, partimos de la imagen original cargada y redimensionada igual
        base_img = np.array(_Image.open(image_path).convert("RGB").resize(
            (bbox_arr.shape[1], bbox_arr.shape[0]), _Image.BILINEAR))
        bbox_bgr = cv2.cvtColor(base_img, cv2.COLOR_RGB2BGR)
        for det in dets:
            x1, y1, x2, y2 = map(int, det["bbox"])
            color = tuple(int(c) for c in cam.colors[det["class_id"]])
            cv2.rectangle(bbox_bgr, (x1, y1), (x2, y2), color, 2)
            cv2.putText(bbox_bgr, det["label"], (x1, max(y1 - 6, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
        _Image.fromarray(cv2.cvtColor(bbox_bgr, cv2.COLOR_BGR2RGB)).save(bbox_path)

        # Redibujar combined sobre el heatmap con la lista filtrada
        heatmap_arr = np.array(result["heatmap_image"])
        combined_bgr = cv2.cvtColor(heatmap_arr, cv2.COLOR_RGB2BGR)
        for det in dets:
            x1, y1, x2, y2 = map(int, det["bbox"])
            color = tuple(int(c) for c in cam.colors[det["class_id"]])
            cv2.rectangle(combined_bgr, (x1, y1), (x2, y2), color, 2)
            cv2.putText(combined_bgr, det["label"], (x1, max(y1 - 6, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
        _Image.fromarray(cv2.cvtColor(combined_bgr, cv2.COLOR_BGR2RGB)).save(combined_path)

        # Guardar array crudo y calcular estadísticas
        grayscale = result.get("grayscale_cam")
        if grayscale is not None:
            np.save(arrays_path, grayscale)
            heatmap_stats = {
                "heatmap_shape": list(grayscale.shape),
                "heatmap_min": float(grayscale.min()),
                "heatmap_max": float(grayscale.max()),
                "heatmap_normalized": bool(
                    float(grayscale.min()) >= 0.0 and float(grayscale.max()) <= 1.0
                ),
                "execution_time_seconds": round(execution_time, 4),
            }
        else:
            heatmap_stats = {"execution_time_seconds": round(execution_time, 4)}

        deletion_metrics = None
        deletion_score_root = None
        if args.compute_deletion:
            target_ids = (
                {int(c.strip()) for c in args.classes.split(",") if c.strip()}
                if args.classes else {0, 2, 16}
            )
            try:
                deletion_metrics = _compute_cam_deletion(
                    cam=cam,
                    image_path=image_path,
                    grayscale_cam=grayscale,
                    target_class_ids=target_ids,
                    detections=dets,
                    deletion_steps=args.deletion_steps,
                    deletion_fill=args.deletion_fill,
                    device=device,
                    weights_path=weights,
                )
                if deletion_metrics.get("status") == "computed":
                    deletion_score_root = deletion_metrics.get("deletion_score")
            except Exception as exc:
                deletion_metrics = {
                    "status": "not_computed",
                    "reason": f"unexpected_error:{type(exc).__name__}",
                }

        json_payload = {
            "created_at": timestamp,
            "weights": str(weights),
            "input": str(image_path),
            "heatmap_image": str(heatmap_path),
            "bounding_boxes_image": str(bbox_path),
            "combined_image": str(combined_path),
            "arrays_path": str(arrays_path),
            "config": result["config"],
            "metrics": result["metrics"],
            "heatmap_stats": heatmap_stats,
        }
        if deletion_metrics is not None:
            json_payload["deletion_metrics"] = deletion_metrics
            json_payload["deletion_score"] = deletion_score_root

        _write_json(metrics_path, json_payload)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Unified XAI runner")
    parser.add_argument("--method", choices=["drise", "gradcampp", "mfpp"], required=True)

    parser.add_argument("--input", default=None, help="Input image or folder")
    parser.add_argument("--weights", default=None, help="Model weights path")
    parser.add_argument("--device", default="cuda:0")

    # DRISE options
    parser.add_argument("--model-device", dest="model_device", default="cuda:0")
    parser.add_argument("--gpu-batch", dest="gpu_batch", type=int, default=100)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--conf-thre", dest="conf_thre", type=float, default=0.7)
    parser.add_argument("--mask-type", dest="mask_type", choices=["rise", "slidingw", "mfpp"], default="rise")
    parser.add_argument("--load-masks", dest="load_masks", action="store_true")
    parser.add_argument("--N", type=int, default=5000)
    parser.add_argument("--p1", type=float, default=0.25)
    parser.add_argument("--resolution", type=int, default=8)
    parser.add_argument("--window-size", dest="window_size", type=int, default=64)
    parser.add_argument("--num-levels", dest="num_levels", type=int, default=5)
    parser.add_argument("--target-classes", dest="target_classes", default="0")

    # Grad-CAM++ options
    parser.add_argument("--cam-method", dest="cam_method", default="EigenGradCAM")
    parser.add_argument("--cam-layers", dest="cam_layers", default="12,17,21")
    parser.add_argument("--cam-conf-threshold", dest="cam_conf_threshold", type=float, default=0.2)
    parser.add_argument("--cam-ratio", dest="cam_ratio", type=float, default=0.02)
    parser.add_argument("--cam-show-box", dest="cam_show_box", action="store_true")
    parser.add_argument("--cam-renormalize", dest="cam_renormalize", action="store_true")
    # Output naming
    parser.add_argument("--cam-tag", dest="cam_tag", default=None,
                        help="Short label used in filenames (e.g. GradCAMpp)")
    parser.add_argument("--no-timestamp", dest="no_timestamp", action="store_true",
                        help="Omit timestamp from output filenames")
    parser.add_argument("--output-format", dest="output_format",
                        choices=["png", "jpg"], default="png",
                        help="Output image format")
    # Detection filtering
    parser.add_argument("--classes", default=None,
                        help="Comma-separated COCO class IDs to show in combined, e.g. 0,16")
    parser.add_argument("--max-det", dest="max_det", type=int, default=None,
                        help="Max detections drawn in combined (highest confidence first)")
    # Deletion (CAM only)
    parser.add_argument("--compute-deletion", dest="compute_deletion", action="store_true",
                        help="Compute deletion AUC per target class on CAM and persist in JSON.")
    parser.add_argument("--deletion-steps", dest="deletion_steps", type=int, default=10,
                        help="Approx. number of deletion steps (covers 0..100%% of pixels).")
    parser.add_argument("--deletion-fill", dest="deletion_fill",
                        choices=["zero", "mean"], default="zero",
                        help="Pixel substrate for deletion: zero (black) or per-channel mean.")

    return parser


def main() -> None:
    src_dir = _add_src_to_path()
    parser = _build_parser()
    args = parser.parse_args()

    if args.method == "drise":
        _run_drise(args, src_dir)
    elif args.method == "mfpp":
        args.mask_type = "mfpp"
        _run_drise(args, src_dir, results_subdir="mfpp")
    else:
        _run_gradcampp(args, src_dir)


if __name__ == "__main__":
    main()
