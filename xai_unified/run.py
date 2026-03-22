import argparse
import csv
import json
import os
import subprocess
import sys
from datetime import datetime
from itertools import product
from pathlib import Path


CAM_METHOD_CHOICES = [
    "EigenCAM",
    "EigenGradCAM",
    "GradCAM",
    "GradCAMPlusPlus",
    "HiResCAM",
    "LayerCAM",
    "RandomCAM",
    "XGradCAM",
]
CAM_BACKWARD_CHOICES = ["class", "box", "all"]
CAM_TARGET_MODE_CHOICES = ["top1", "topk", "top_ratio", "all"]
CAM_PROFILE_CHOICES = ["current", "legacy"]
VALID_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _add_src_to_path() -> Path:
    src_dir = Path(__file__).resolve().parent / "src"
    sys.path.insert(0, str(src_dir))
    existing = os.environ.get("PYTHONPATH", "")
    os.environ["PYTHONPATH"] = str(src_dir) + (os.pathsep + existing if existing else "")
    return src_dir


def _run_drise(args: argparse.Namespace, src_dir: Path) -> None:
    script = src_dir / "drise" / "scripts" / "drise_yolov8_alldetections.py"
    data_dir = args.input or (Path("data") / "images" / "use_case")
    model_path = args.weights or (Path("data") / "images" / "use_case" / "models" / "best.pt")
    results_dir = Path("results") / "drise"
    mask_cache_dir = results_dir / "cache" / "masks"

    results_dir.mkdir(parents=True, exist_ok=True)
    if args.load_masks:
        mask_cache_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        str(script),
        "--model_path",
        str(model_path),
        "--datadir",
        str(data_dir) + os.sep,
        "--results_dir",
        str(results_dir),
        "--mask_cache_dir",
        str(mask_cache_dir),
        "--device",
        args.device,
        "--model_device",
        args.model_device,
        "--gpu_batch",
        str(args.gpu_batch),
        "--height",
        str(args.height),
        "--width",
        str(args.width),
        "--conf_thre",
        str(args.conf_thre),
        "--mask_type",
        args.mask_type,
        "--N",
        str(args.N),
        "--p1",
        str(args.p1),
        "--resolution",
        str(args.resolution),
        "--window_size",
        str(args.window_size),
        "--num_levels",
        str(args.num_levels),
        "--target_classes",
        args.target_classes,
    ]
    if args.load_masks:
        cmd.append("--load_masks")

    env = os.environ.copy()
    env["PYTHONPATH"] = str(src_dir) + (os.pathsep + env.get("PYTHONPATH", ""))
    subprocess.run(cmd, check=True, env=env)


def _parse_csv_values(value: str):
    return [item.strip() for item in value.split(",") if item.strip()]


def _parse_int_csv(value: str):
    return [int(item) for item in _parse_csv_values(value)]


def _parse_float_csv(value: str):
    return [float(item) for item in _parse_csv_values(value)]


def _parse_layer_groups(value: str):
    groups = []
    for group in value.split(";"):
        group = group.strip()
        if not group:
            continue
        groups.append(_parse_int_csv(group))
    return groups


def _slug(value: str) -> str:
    safe = []
    for char in value:
        if char.isalnum() or char in {"-", "_"}:
            safe.append(char)
        elif char == ".":
            safe.append("p")
        else:
            safe.append("-")
    return "".join(safe).strip("-") or "cfg"


def _make_json_safe(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: _make_json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_make_json_safe(item) for item in value]
    return value


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_make_json_safe(payload), indent=2), encoding="utf-8")


def _write_csv(path: Path, records) -> None:
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = []
    for record in records:
        for key in record.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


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
    }
    for key, path in directories.items():
        if key == "root":
            continue
        path.mkdir(parents=True, exist_ok=True)
    return directories


def _apply_cam_profile(args: argparse.Namespace):
    """
    Recover the original Grad-CAM++ runtime profile when requested.

    `legacy` mirrors the historical project behavior before target selection,
    layer comparison and extra CAM controls were added:
    - method: EigenGradCAM
    - layers: 12,17,21
    - conf threshold: 0.2
    - backward target: all
    - target selection: all detections above threshold
    - no detector boxes over the heatmap by default
    - original implicit letterbox preprocessing (no fixed input_size override)
    """
    if args.cam_profile == "legacy":
        args.cam_method = "EigenGradCAM"
        args.cam_layers = "12,17,21"
        args.cam_conf_threshold = 0.2
        args.cam_ratio = 0.02
        args.cam_backward_type = "all"
        args.cam_target_mode = "all"
        args.cam_topk = 1
        args.cam_show_box = False
        args.cam_renormalize = False
        return None

    return (args.height, args.width)


def _build_gradcam_configs(args: argparse.Namespace):
    default_layers = _parse_int_csv(args.cam_layers)
    layer_groups = _parse_layer_groups(args.cam_compare_layers) if args.cam_compare_layers else [default_layers]
    methods = _parse_csv_values(args.cam_compare_methods) if args.cam_compare_methods else [args.cam_method]
    backward_types = (
        _parse_csv_values(args.cam_compare_backward_types)
        if args.cam_compare_backward_types
        else [args.cam_backward_type]
    )
    target_modes = (
        _parse_csv_values(args.cam_compare_target_modes)
        if args.cam_compare_target_modes
        else [args.cam_target_mode]
    )
    topks = _parse_int_csv(args.cam_compare_topks) if args.cam_compare_topks else [args.cam_topk]
    ratios = _parse_float_csv(args.cam_compare_ratios) if args.cam_compare_ratios else [args.cam_ratio]

    configs = []
    seen = set()
    for method, layers, backward_type, target_mode in product(
        methods,
        layer_groups,
        backward_types,
        target_modes,
    ):
        if method not in CAM_METHOD_CHOICES:
            raise ValueError(f"Unsupported CAM method: {method}")
        if backward_type not in CAM_BACKWARD_CHOICES:
            raise ValueError(f"Unsupported CAM backward type: {backward_type}")
        if target_mode not in CAM_TARGET_MODE_CHOICES:
            raise ValueError(f"Unsupported CAM target mode: {target_mode}")

        active_topks = topks if target_mode == "topk" else [args.cam_topk]
        active_ratios = ratios if target_mode == "top_ratio" else [args.cam_ratio]
        for topk in active_topks:
            for ratio in active_ratios:
                key = (
                    method,
                    tuple(layers),
                    backward_type,
                    target_mode,
                    int(topk),
                    float(ratio),
                )
                if key in seen:
                    continue
                seen.add(key)
                configs.append(
                    {
                        "method": method,
                        "layers": list(layers),
                        "backward_type": backward_type,
                        "target_mode": target_mode,
                        "topk": int(topk),
                        "ratio": float(ratio),
                    }
                )
    return configs


def _format_config_tag(config) -> str:
    layers_tag = "-".join(str(layer) for layer in config["layers"])
    parts = [
        config["method"],
        f"layers-{layers_tag}",
        f"target-{config['target_mode']}",
        f"backward-{config['backward_type']}",
    ]
    if config["target_mode"] == "topk":
        parts.append(f"topk-{config['topk']}")
    if config["target_mode"] == "top_ratio":
        parts.append(f"ratio-{config['ratio']:.3f}")
    return "_".join(_slug(part) for part in parts)


def _flatten_record(image_path: Path, config_tag: str, result):
    metrics = dict(result["metrics"])
    config = dict(result["config"])
    record = {
        "image_path": str(image_path),
        "config_tag": config_tag,
    }
    for key, value in config.items():
        record[key] = ",".join(str(item) for item in value) if isinstance(value, list) else value
    for key, value in metrics.items():
        if isinstance(value, list):
            record[key] = "|".join(str(item) for item in value)
        else:
            record[key] = value
    return record


def _comparison_requested(args: argparse.Namespace) -> bool:
    return any(
        [
            args.cam_compare_methods,
            args.cam_compare_layers,
            args.cam_compare_backward_types,
            args.cam_compare_target_modes,
            args.cam_compare_topks,
            args.cam_compare_ratios,
        ]
    )


def _run_gradcampp(args: argparse.Namespace, src_dir: Path) -> None:
    from gradcampp.YOLOv8_Explainer import yolov8_heatmap

    weights = args.weights or (Path("data") / "images" / "use_case" / "models" / "best.pt")
    input_path = Path(args.input) if args.input else (Path("data") / "images" / "use_case" / "00901.jpg")
    output_dirs = _prepare_output_dirs(Path("results") / "gradcampp")
    cam_input_size = _apply_cam_profile(args)

    input_images = _collect_input_images(input_path)
    configs = _build_gradcam_configs(args)
    compare_mode = _comparison_requested(args) or len(configs) > 1

    try:
        import torch

        device = torch.device(args.device) if isinstance(args.device, str) else args.device
    except Exception:
        device = args.device

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if compare_mode:
        compare_name = f"{input_path.stem}_{timestamp}" if input_path.is_file() else f"{input_path.name}_{timestamp}"
        heatmaps_dir = output_dirs["heatmaps"] / "comparisons" / compare_name
        metrics_dir = output_dirs["metrics"] / "comparisons" / compare_name
        heatmaps_dir.mkdir(parents=True, exist_ok=True)
        metrics_dir.mkdir(parents=True, exist_ok=True)
        records = []
        saved_bbox_images = set()

        for config in configs:
            cam = yolov8_heatmap(
                weight=str(weights),
                device=device,
                method=config["method"],
                layer=config["layers"],
                conf_threshold=args.cam_conf_threshold,
                ratio=config["ratio"],
                show_box=args.cam_show_box,
                renormalize=args.cam_renormalize,
                input_size=cam_input_size,
                backward_type=config["backward_type"],
                target_mode=config["target_mode"],
                topk=config["topk"],
                verbose=args.cam_verbose,
            )
            config_tag = _format_config_tag(config)
            try:
                for image_path in input_images:
                    result = cam.explain_image(str(image_path))
                    if result is None:
                        continue
                    bbox_path = output_dirs["bounding_boxes"] / f"{image_path.stem}_detector_boxes.png"
                    if image_path.stem not in saved_bbox_images:
                        result["bounding_boxes_image"].save(bbox_path)
                        saved_bbox_images.add(image_path.stem)
                    heatmap_path = heatmaps_dir / f"{image_path.stem}_{config_tag}_heatmap.png"
                    result["heatmap_image"].save(heatmap_path)
                    record = _flatten_record(image_path, config_tag, result)
                    record["bounding_boxes_path"] = str(bbox_path)
                    record["heatmap_path"] = str(heatmap_path)
                    records.append(record)
            finally:
                cam.release()

        _write_csv(metrics_dir / "metrics.csv", records)
        _write_json(
            metrics_dir / "manifest.json",
            {
                "created_at": timestamp,
                "weights": str(weights),
                "input": str(input_path),
                "compare_mode": True,
                "fixed_args": {
                    "cam_conf_threshold": args.cam_conf_threshold,
                    "cam_show_box": args.cam_show_box,
                    "cam_renormalize": args.cam_renormalize,
                    "cam_profile": args.cam_profile,
                    "height": args.height,
                    "width": args.width,
                },
                "configs": configs,
            },
        )
        print(f"[GRADCAM] comparison_heatmaps={heatmaps_dir}")
        print(f"[GRADCAM] comparison_metrics={metrics_dir / 'metrics.csv'}")
        return

    config = configs[0]
    cam = yolov8_heatmap(
        weight=str(weights),
        device=device,
        method=config["method"],
        layer=config["layers"],
        conf_threshold=args.cam_conf_threshold,
        ratio=config["ratio"],
        show_box=args.cam_show_box,
        renormalize=args.cam_renormalize,
        input_size=cam_input_size,
        backward_type=config["backward_type"],
        target_mode=config["target_mode"],
        topk=config["topk"],
        verbose=args.cam_verbose,
    )
    config_tag = _format_config_tag(config)
    try:
        for image_path in input_images:
            result = cam.explain_image(str(image_path))
            if result is None:
                continue
            bbox_path = output_dirs["bounding_boxes"] / f"{image_path.stem}_{config_tag}_boxes.png"
            heatmap_path = output_dirs["heatmaps"] / f"{image_path.stem}_{config_tag}_heatmap.png"
            metrics_path = output_dirs["metrics"] / f"{image_path.stem}_{config_tag}.json"
            result["bounding_boxes_image"].save(bbox_path)
            result["heatmap_image"].save(heatmap_path)
            _write_json(
                metrics_path,
                {
                    "created_at": timestamp,
                    "weights": str(weights),
                    "input": str(image_path),
                    "bounding_boxes_image": str(bbox_path),
                    "heatmap_image": str(heatmap_path),
                    "cam_profile": args.cam_profile,
                    "config": result["config"],
                    "metrics": result["metrics"],
                },
            )
            print(f"[GRADCAM] bounding_boxes={bbox_path}")
            print(f"[GRADCAM] heatmap={heatmap_path}")
            print(f"[GRADCAM] metrics={metrics_path}")
    finally:
        cam.release()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Unified XAI runner")
    parser.add_argument("--method", choices=["drise", "gradcampp"], required=True)

    parser.add_argument("--input", default=None, help="Input image or folder")
    parser.add_argument("--weights", default=None, help="Model weights path")
    parser.add_argument("--device", default="cuda:0")

    # D-RISE options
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
    parser.add_argument("--cam-profile", dest="cam_profile", choices=CAM_PROFILE_CHOICES, default="current")
    parser.add_argument("--cam-method", dest="cam_method", default="EigenGradCAM", choices=CAM_METHOD_CHOICES)
    parser.add_argument("--cam-layers", dest="cam_layers", default="15,18,21")
    parser.add_argument("--cam-conf-threshold", dest="cam_conf_threshold", type=float, default=0.25)
    parser.add_argument("--cam-ratio", dest="cam_ratio", type=float, default=0.02)
    parser.add_argument("--cam-backward-type", dest="cam_backward_type", choices=CAM_BACKWARD_CHOICES, default="class")
    parser.add_argument("--cam-target-mode", dest="cam_target_mode", choices=CAM_TARGET_MODE_CHOICES, default="top1")
    parser.add_argument("--cam-topk", dest="cam_topk", type=int, default=1)
    parser.add_argument("--cam-show-box", dest="cam_show_box", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cam-renormalize", dest="cam_renormalize", action="store_true")
    parser.add_argument("--cam-verbose", dest="cam_verbose", action="store_true")

    # Grad-CAM++ comparison options
    parser.add_argument("--cam-compare-methods", dest="cam_compare_methods", default=None)
    parser.add_argument("--cam-compare-layers", dest="cam_compare_layers", default=None)
    parser.add_argument("--cam-compare-backward-types", dest="cam_compare_backward_types", default=None)
    parser.add_argument("--cam-compare-target-modes", dest="cam_compare_target_modes", default=None)
    parser.add_argument("--cam-compare-topks", dest="cam_compare_topks", default=None)
    parser.add_argument("--cam-compare-ratios", dest="cam_compare_ratios", default=None)

    return parser


def main() -> None:
    src_dir = _add_src_to_path()
    parser = _build_parser()
    args = parser.parse_args()

    if args.method == "drise":
        _run_drise(args, src_dir)
    else:
        _run_gradcampp(args, src_dir)


if __name__ == "__main__":
    main()
