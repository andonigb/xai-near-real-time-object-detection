import argparse
import json
import os
import ssl
from pathlib import Path

import numpy as np
import torchvision
from PIL import Image
from ultralytics import YOLO

from drise.utils.plot_utils import (
    build_heatmap_overlay,
    draw_bbox_on_image,
    format_detection_label,
    save_rgb_image,
)
from drise.utils.utils import normalize_bboxes
from drise.xai.drise_batch import DRISEBatch

ssl._create_default_https_context = ssl._create_unverified_context

VALID_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument("--model_device", default="cuda:2")
    parser.add_argument("--gpu_batch", type=int, default=100)

    parser.add_argument("--model_path", default="data/images/use_case/models/best.pt")
    parser.add_argument("--datadir", default="data/images/use_case/")
    parser.add_argument("--labels_dir", default="data/images/use_case/")
    parser.add_argument("--saliency_map_dir", default="results/drise/heatmaps/")
    parser.add_argument("--bounding_boxes_dir", default="results/drise/bounding_boxes/")
    parser.add_argument("--metrics_dir", default="results/drise/metrics/")
    parser.add_argument("--combined_dir", default="results/drise/combined/")
    parser.add_argument("--maskdir", default="results/drise/cache/masks/")
    parser.add_argument("--arrays_dir", default="results/drise/arrays/")
    parser.add_argument("--unified_dir", default="results/drise/unified_jpg/")

    parser.add_argument("--img_name", default="00901")
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--conf_thre", type=float, default=0.7)
    parser.add_argument("--num_levels", type=int, default=5, help="For segmentation algorithm")

    parser.add_argument("--load_masks", action="store_true")
    parser.add_argument("--mask_type", choices=["rise", "slidingw", "mfpp"], default="rise")
    parser.add_argument("--N", type=int, default=5000)
    parser.add_argument("--p1", type=float, default=0.25)
    parser.add_argument("--resolution", type=int, default=8)
    parser.add_argument("--window_size", type=int, default=64)
    parser.add_argument("--target_classes", default="0")
    return parser


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def list_input_images(data_path):
    root = Path(data_path)
    if root.is_file():
        return [root]
    if not root.exists():
        raise FileNotFoundError(f"Input path does not exist: {root}")
    return [
        path
        for path in sorted(root.iterdir())
        if path.is_file() and path.suffix.lower() in VALID_IMAGE_SUFFIXES
    ]


def get_model_type(model_path):
    path = Path(model_path)
    if path.parent.parent.name:
        return path.parent.parent.name
    return path.stem


def get_mask_filename(args, img_name=None):
    if args.mask_type == "slidingw":
        return f"{args.mask_type}_w{args.window_size}_s{args.resolution}_{args.height}x{args.width}"
    if args.mask_type == "mfpp":
        if img_name is not None:
            return f"{args.mask_type}_img{img_name}_n{args.N}_p{args.p1}_{args.height}x{args.width}"
        return f"{args.mask_type}_n{args.N}_p{args.p1}_{args.height}x{args.width}"
    return f"{args.mask_type}_n{args.N}_s{args.resolution}_p{args.p1}_{args.height}x{args.width}"


def maybe_load_or_generate_masks(explainer, args, mask_filename, img_np=None):
    mask_path = Path(args.maskdir) / f"{mask_filename}.npy"
    should_save_cache = args.load_masks

    if args.load_masks and mask_path.exists():
        explainer.load_masks(str(mask_path))
        print(f"Masks loaded from {mask_path}")
        return

    save_path = str(mask_path) if should_save_cache else None
    if args.mask_type == "rise":
        explainer.generate_masks_rise(N=args.N, s=args.resolution, p1=args.p1, savepath=save_path)
        print("Masks generation finished")
    elif args.mask_type == "slidingw":
        explainer.generate_sliding_window_masks(
            window_size=(args.window_size, args.window_size),
            stride=args.resolution,
            savepath=save_path,
        )
        print("Masks generation finished")
    else:
        if img_np is None:
            raise ValueError("MFPP requires the current image array to generate masks.")
        explainer.generate_mask_mfpp(
            img_np=img_np,
            N=args.N,
            p1=args.p1,
            num_levels=args.num_levels,
            savepath=save_path,
        )
        print("Masks MFPP generation finished")


def _normalize_frame_name(name):
    """Garantiza prefijo 'frame_' exactamente una vez."""
    if name.startswith("frame_"):
        return name
    return f"frame_{name}"


def build_detection_stem(img_name, N, height, width, target_class, valid_det_index):
    frame = _normalize_frame_name(img_name)
    return f"{frame}_drise_n{N}_{height}x{width}_class{target_class}_det-{valid_det_index:02d}"


def save_metrics(metrics_path, payload):
    ensure_dir(Path(metrics_path).parent)
    with open(metrics_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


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


def get_class_name(names, class_id):
    if isinstance(names, dict):
        return str(names.get(class_id, class_id))
    if isinstance(names, (list, tuple)) and 0 <= class_id < len(names):
        return str(names[class_id])
    return str(class_id)


def main():
    args = build_parser().parse_args()
    args.target_classes = [int(cls) for cls in args.target_classes.split(",")] if args.target_classes != "" else [1]

    ensure_dir(args.saliency_map_dir)
    ensure_dir(args.bounding_boxes_dir)
    ensure_dir(args.metrics_dir)
    ensure_dir(args.combined_dir)
    ensure_dir(args.maskdir)
    ensure_dir(args.arrays_dir)
    ensure_dir(args.unified_dir)

    model = YOLO(args.model_path, task="detect").to(args.model_device)
    explainer = DRISEBatch(
        model=model,
        input_size=(args.height, args.width),
        device=args.device,
        gpu_batch=args.gpu_batch,
    )

    preprocess = torchvision.transforms.Compose([torchvision.transforms.ToTensor()])
    input_images = list_input_images(args.datadir)

    if args.mask_type != "mfpp":
        shared_mask_filename = get_mask_filename(args)
        maybe_load_or_generate_masks(explainer, args, shared_mask_filename)
    else:
        shared_mask_filename = None

    for image_path in input_images:
        img_name = image_path.stem
        orig_img = Image.open(image_path).convert("RGB")
        resized_img = orig_img.resize((args.width, args.height), Image.LANCZOS)
        img_np = np.array(resized_img)

        if args.mask_type == "mfpp":
            specific_mask_filename = get_mask_filename(args, img_name=img_name)
            maybe_load_or_generate_masks(explainer, args, specific_mask_filename, img_np=img_np)
            output_mask_filename = get_mask_filename(args)
        else:
            output_mask_filename = shared_mask_filename

        tensor = preprocess(resized_img).unsqueeze(0).to(args.device)
        results = model.predict(tensor, verbose=False)
        names = getattr(results[0], "names", getattr(model, "names", {}))

        # Pre-filtrado: target_classes + conf_thre, antes de aplicar la política.
        cands = []
        for det_index, box in enumerate(results[0].boxes):
            score = float(box.conf.item())
            cid = int(box.cls.item())
            if cid not in args.target_classes:
                continue
            if score < args.conf_thre:
                continue
            cands.append({"class_id": cid, "confidence": score, "_box": box, "_idx": det_index})

        kept = _apply_class_policy(cands)
        summary = ", ".join(
            f"{get_class_name(names, k['class_id'])}@{k['confidence']:.2f}" for k in kept
        )
        print(f"\nImage: {img_name}, {len(results[0].boxes)} dets -> {len(kept)} kept ({summary})")

        metrics_payload = {
            "image_name": img_name,
            "image_path": str(image_path),
            "mask_type": args.mask_type,
            "mask_filename": output_mask_filename,
            "detections": [],
        }

        valid_det_count = 0
        all_saliency_maps = []
        all_bbox_labels = []

        for cand in kept:
            box = cand["_box"]
            det_index = cand["_idx"]
            score = cand["confidence"]
            target_class = cand["class_id"]
            class_name = get_class_name(names, target_class)
            label = format_detection_label(class_name, score)

            bbox = box.xyxy[0].cpu().numpy().tolist()
            x1, y1, x2, y2 = bbox
            target_bbox = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
            target_norm_bbox = normalize_bboxes(
                bboxes=[target_bbox],
                img_height=args.height,
                img_width=args.width,
            )[0]

            valid_det_count += 1

            # D-RISE explains the detector's real predicted box for this class.
            saliency = explainer(
                x=tensor,
                target_class_indices=[target_class],
                target_bbox=target_bbox,
            )

            for _, saliency_map in saliency.items():
                stem = build_detection_stem(
                    img_name=img_name,
                    N=args.N,
                    height=args.height,
                    width=args.width,
                    target_class=target_class,
                    valid_det_index=valid_det_count,
                )
                # .jpg solo para salidas visuales; .npy y .json no cambian
                heatmap_path = Path(args.saliency_map_dir) / f"{stem}.jpg"
                bbox_path = Path(args.bounding_boxes_dir) / f"{stem}_bbox.jpg"
                combined_path = Path(args.combined_dir) / f"{stem}_combined.jpg"

                # The heatmap uses the same detector input image as the combined view.
                heatmap_image = build_heatmap_overlay(img_np, saliency_map)
                bbox_image = draw_bbox_on_image(img_np, bbox, label=label)
                combined_image = draw_bbox_on_image(heatmap_image, bbox, label=label)

                save_rgb_image(heatmap_image, heatmap_path)
                save_rgb_image(bbox_image, bbox_path)
                save_rgb_image(combined_image, combined_path)

                array_path = Path(args.arrays_dir) / f"{stem}.npy"
                np.save(array_path, saliency_map)

                all_saliency_maps.append(saliency_map)
                all_bbox_labels.append((bbox, label))

                metrics_payload["detections"].append(
                    {
                        "detection_index": det_index,
                        "class_id": target_class,
                        "class_name": class_name,
                        "confidence": score,
                        "label": label,
                        "bbox_xyxy": bbox,
                        "bbox_polygon": target_bbox,
                        "bbox_normalized": target_norm_bbox,
                        "npy_stem": stem,
                        "heatmap_path": str(heatmap_path),
                        "bounding_box_path": str(bbox_path),
                        "combined_image": str(combined_path),
                    }
                )

        # --- Salida visual unificada por frame (NO analitica) ---
        if all_saliency_maps:
            unified_saliency = np.maximum.reduce(all_saliency_maps)
            unified_overlay = build_heatmap_overlay(img_np, unified_saliency)
            for bbox_xyxy, lbl in all_bbox_labels:
                unified_overlay = draw_bbox_on_image(unified_overlay, bbox_xyxy, label=lbl)
            frame_tag = _normalize_frame_name(img_name)
            unified_stem = f"{frame_tag}_drise_n{args.N}_{args.height}x{args.width}_combined_all"
            unified_path = Path(args.unified_dir) / f"{unified_stem}.jpg"
            save_rgb_image(unified_overlay, unified_path)
            print(f"Unified frame saved: {unified_path}")

        frame_tag = _normalize_frame_name(img_name)
        metrics_path = Path(args.metrics_dir) / f"{frame_tag}_drise_n{args.N}_{args.height}x{args.width}.json"
        save_metrics(metrics_path, metrics_payload)


if __name__ == "__main__":
    main()
