import argparse
import json
import os
import ssl

import numpy as np
from PIL import Image
import torchvision
from ultralytics import YOLO

from drise.utils.plot_utils import (
    plot_image_with_bboxes,
    plot_saliency_and_targetbb_on_image,
)
from drise.utils.utils import normalize_bboxes
from drise.xai.drise_batch import DRISEBatch

ssl._create_default_https_context = ssl._create_unverified_context


def trace(message):
    """
    Small helper for temporary audit logs.
    """
    print(f"[TRACE] {message}")


def resolve_class_name(class_names, class_id):
    """
    Map a detector class id to a human readable class name when YOLO exposes it.
    """
    if isinstance(class_names, dict):
        return class_names.get(class_id, f"class_{class_id}")
    if isinstance(class_names, (list, tuple)) and 0 <= class_id < len(class_names):
        return str(class_names[class_id])
    return f"class_{class_id}"


def sanitize_filename_part(value):
    """
    Keep filenames readable while removing characters that can break paths.
    """
    safe_value = "".join(char if char.isalnum() or char in ("-", "_") else "_" for char in str(value))
    safe_value = safe_value.strip("_")
    return safe_value or "unknown"


def xyxy_to_polygon(bbox_xyxy):
    """
    Convert an xyxy bounding box to the 4-vertex format expected by the XAI pipeline.
    """
    x1, y1, x2, y2 = [float(coord) for coord in bbox_xyxy]
    return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]


def extract_detector_predictions(result, conf_threshold, image_shape, class_names=None):
    """
    Extract the real detector predictions returned by YOLO.

    Inputs:
    - result: `results[0]` from `model.predict(...)`
    - conf_threshold: minimum confidence to keep a detection
    - image_shape: shape of the image used by the detector
    - class_names: optional YOLO class-name mapping

    Output:
    - List of detections with:
      - bbox in xyxy pixel coordinates
      - bbox_polygon for DRISE / normalization
      - class_id
      - class_name
      - confidence
      - ready-to-draw label
    """
    detections = []
    image_height, image_width = image_shape[:2]

    if result is None or result.boxes is None:
        return detections

    for det_index, box in enumerate(result.boxes):
        # YOLO stores the detector confidence directly inside each predicted box.
        confidence = float(box.conf.item())
        if confidence < conf_threshold:
            print(f'Bounding Box {det_index} conf {confidence:.4f} too low; discarded!')
            continue

        # YOLO stores the predicted class id inside box.cls.
        class_id = int(box.cls.item())
        class_name = resolve_class_name(class_names, class_id)

        # YOLO stores the real detector bounding box in box.xyxy.
        bbox_xyxy = box.xyxy[0].detach().cpu().numpy().astype(float)
        x1, y1, x2, y2 = bbox_xyxy.tolist()
        bbox_xyxy = [
            float(np.clip(x1, 0, max(image_width - 1, 0))),
            float(np.clip(y1, 0, max(image_height - 1, 0))),
            float(np.clip(x2, 0, max(image_width - 1, 0))),
            float(np.clip(y2, 0, max(image_height - 1, 0))),
        ]

        bbox_polygon = xyxy_to_polygon(bbox_xyxy)
        normalized_bbox = normalize_bboxes(
            bboxes=[bbox_polygon],
            img_height=image_height,
            img_width=image_width,
        )[0]

        detection = {
            "detection_index": det_index,
            "bbox": bbox_xyxy,
            "bbox_polygon": bbox_polygon,
            "bbox_normalized": normalized_bbox,
            "class_id": class_id,
            "class_name": class_name,
            "confidence": confidence,
            "label": f"{class_name} {confidence:.2f}",
        }
        detections.append(detection)

        print(
            f'Bounding Box {det_index} class {class_id} ({class_name}) '
            f'conf {confidence:.4f} bbox {bbox_xyxy}'
        )

    return detections


def save_detector_visualization(img_name, image_np, detections, visualization_dir):
    """
    Save the original detector frame with all predicted boxes drawn on top.

    Inputs:
    - img_name: image identifier
    - image_np: resized image used during detector inference
    - detections: list of extracted detector predictions
    - visualization_dir: root output folder

    Output:
    - Annotated image with the detector predictions
    - Path where it was saved
    """
    detections_path = os.path.join(visualization_dir, f"{img_name}_boxes.jpg")

    # Draw every real detector box on the same frame used by the detector so coordinates stay aligned.
    detections_image = plot_image_with_bboxes(
        img_np=image_np,
        bboxes=detections,
        title=f"Detector predictions for {img_name}",
        save_to=detections_path,
        show=False,
        return_image=True,
    )
    trace(f"saved detector boxes image -> {detections_path}")
    return detections_image, detections_path


def save_detection_heatmap(img_name, image_np, detection, saliency_map, heatmaps_dir):
    """
    Save the final explanatory heatmap for one detector prediction.

    Inputs:
    - img_name: image identifier
    - image_np: resized image used by the detector / explainer
    - detection: one detector prediction
    - saliency_map: saliency map associated with that detection
    - heatmaps_dir: output folder for final D-RISE explanations

    Output:
    - heatmap_path: heatmap + predicted detector box
    """
    class_token = sanitize_filename_part(detection["class_name"])
    heatmap_filename = (
        f"{img_name}_det_{detection['detection_index']:02d}_{class_token}_heatmap.jpg"
    )
    heatmap_path = os.path.join(heatmaps_dir, heatmap_filename)

    # The heatmap still uses the real detector box; no box is derived from the explanation.
    plot_saliency_and_targetbb_on_image(
        height=image_np.shape[0],
        width=image_np.shape[1],
        saliency_map=saliency_map,
        img=image_np,
        img_name=img_name,
        target_class_id=detection["class_id"],
        predicted_bboxes=[detection],
        predicted_labels=[detection["label"]],
        save_to=heatmap_path,
        show=False,
        return_image=False,
    )
    trace(f"saved D-RISE heatmap -> {heatmap_path}")
    return heatmap_path


def save_json(path, payload):
    """
    Persist lightweight metrics/metadata JSON for later analysis.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def build_results_dirs(results_dir):
    """
    Create the minimal output structure shared across methods.
    """
    bounding_boxes_dir = os.path.join(results_dir, "bounding_boxes")
    heatmaps_dir = os.path.join(results_dir, "heatmaps")
    metrics_dir = os.path.join(results_dir, "metrics")
    os.makedirs(bounding_boxes_dir, exist_ok=True)
    os.makedirs(heatmaps_dir, exist_ok=True)
    os.makedirs(metrics_dir, exist_ok=True)
    return bounding_boxes_dir, heatmaps_dir, metrics_dir


#########################
# Arguments
#########################
parser = argparse.ArgumentParser()
# hw related
parser.add_argument("--device", default='cuda:2')
parser.add_argument("--model_device", default='cuda:2')
parser.add_argument("--gpu_batch", type=int, default=100)
# paths
parser.add_argument("--model_path", default='data/images/use_case/models/best.pt')
parser.add_argument("--datadir", default='data/images/use_case/')
parser.add_argument("--results_dir", default='results/drise/')
parser.add_argument("--mask_cache_dir", default='results/drise/cache/masks/')
# data
parser.add_argument("--height", type=int, default=480)
parser.add_argument("--width", type=int, default=640)
parser.add_argument("--conf_thre", type=float, default=0.7)
parser.add_argument("--num_levels", type=int, default=5, help="For segmentation algorithm")
# mask generation
parser.add_argument("--load_masks", action='store_true')
parser.add_argument("--mask_type", choices=['rise', 'slidingw', 'mfpp'], default='rise')
parser.add_argument("--N", type=int, default=5000)
parser.add_argument("--p1", type=float, default=0.25)
parser.add_argument("--resolution", type=int, default=8)
parser.add_argument("--window_size", type=int, default=64)
parser.add_argument("--target_classes", default="0")

args = parser.parse_args()
args.target_classes = [int(cls) for cls in args.target_classes.split(',')] if args.target_classes != "" else [1]

args.bounding_boxes_dir, args.heatmaps_dir, args.metrics_dir = build_results_dirs(args.results_dir)
if args.load_masks:
    os.makedirs(args.mask_cache_dir, exist_ok=True)

#########################
# Define Model
#########################
model = YOLO(args.model_path, task='detect').to(args.model_device)

#########################
# Generate Explainer Instance
#########################
explainer = DRISEBatch(
    model=model,
    input_size=(args.height, args.width),
    device=args.device,
    gpu_batch=args.gpu_batch
)

mask_filename = f'{args.mask_type}_n{args.N}_s{args.resolution}_p{args.p1}_{args.height}x{args.width}'
mask_path = os.path.join(args.mask_cache_dir, mask_filename + '.npy')

if args.load_masks:
    if not os.path.exists(mask_path):
        raise FileNotFoundError(f"Mask cache not found: {mask_path}")
    if args.mask_type != 'mfpp':
        explainer.load_masks(mask_path)
        print('Masks are loaded.')
else:
    if args.mask_type == 'rise':
        explainer.generate_masks_rise(N=args.N, s=args.resolution, p1=args.p1, savepath=None)
        print('Masks generation finished')
    elif args.mask_type == 'slidingw':
        mask_filename = f'{args.mask_type}_w{args.window_size}_s{args.resolution}_{args.height}x{args.width}'
        mask_path = os.path.join(args.mask_cache_dir, mask_filename + '.npy')
        explainer.generate_sliding_window_masks(
            window_size=(args.window_size, args.window_size),
            stride=args.resolution,
            savepath=None,
        )
        print('Masks generation finished')
    else:
        print('MFPP is being used')

#########################
# Explain & Visualize
#########################
preprocess = torchvision.transforms.Compose([
    torchvision.transforms.ToTensor(),
])

# Automatically takes all JPG images in folder.
imgs_name = [
    os.path.splitext(file_name)[0]
    for file_name in os.listdir(args.datadir)
    if os.path.isfile(os.path.join(args.datadir, file_name)) and file_name.lower().endswith('.jpg')
]

for img_name in imgs_name:
    img_path = os.path.join(args.datadir, img_name + '.jpg')
    orig_img = Image.open(img_path)
    resized_img = orig_img.resize((args.width, args.height), Image.LANCZOS)
    img_np = np.array(resized_img)

    if args.mask_type == 'mfpp':
        mask_filename = f'{args.mask_type}_img{img_name}_n{args.N}_p{args.p1}_{args.height}x{args.width}'
        mask_path = os.path.join(args.mask_cache_dir, mask_filename + '.npy')

        if args.load_masks:
            if not os.path.exists(mask_path):
                raise FileNotFoundError(f"Mask cache not found: {mask_path}")
            explainer.load_masks(mask_path)
            print('Masks are loaded.')
        else:
            explainer.generate_mask_mfpp(
                img_np=img_np,
                N=args.N,
                p1=args.p1,
                num_levels=args.num_levels,
                savepath=None,
            )
            print('Masks MFPP generation finished')

        # Re-name avoiding the img_name (issue regarding filename length).
        mask_filename = f'{args.mask_type}_n{args.N}_p{args.p1}_{args.height}x{args.width}'

    tensor = preprocess(resized_img).unsqueeze(0).to(args.device)

    # Detector forward pass:
    # `model.predict(...)` returns the real detector predictions for this image.
    trace(f"base detector inference start image={img_name}")
    results = model.predict(tensor, verbose=False)
    result = results[0]
    class_names = getattr(result, "names", None) or getattr(model, "names", None)
    trace(f"base detector inference end image={img_name} raw_boxes={len(result.boxes)} detector_calls=1")

    print(f'\n\nImage: {img_name}, {len(result.boxes)} raw boxes detected')

    # Extract detector outputs from YOLO:
    # - bounding boxes: `box.xyxy`
    # - class ids: `box.cls`
    # - scores/confidence: `box.conf`
    detections = extract_detector_predictions(
        result=result,
        conf_threshold=args.conf_thre,
        image_shape=img_np.shape,
        class_names=class_names,
    )

    _, _ = save_detector_visualization(
        img_name=img_name,
        image_np=img_np,
        detections=detections,
        visualization_dir=args.bounding_boxes_dir,
    )

    image_metrics = {
        "method": "drise",
        "image_name": img_name,
        "image_path": img_path,
        "bounding_boxes_image": os.path.join(args.bounding_boxes_dir, f"{img_name}_boxes.jpg"),
        "config": {
            "mask_type": args.mask_type,
            "N": args.N,
            "p1": args.p1,
            "resolution": args.resolution,
            "height": args.height,
            "width": args.width,
            "conf_threshold": args.conf_thre,
        },
        "detector_raw_boxes": int(len(result.boxes)),
        "detections_above_threshold": int(len(detections)),
        "detections": [
            {
                "detection_index": detection["detection_index"],
                "class_id": detection["class_id"],
                "class_name": detection["class_name"],
                "confidence": detection["confidence"],
                "label": detection["label"],
                "bbox": detection["bbox"],
            }
            for detection in detections
        ],
        "heatmaps": [],
    }
    if not detections:
        print(f'Image: {img_name} - no detections above threshold {args.conf_thre:.2f}')
        save_json(os.path.join(args.metrics_dir, f"{img_name}.json"), image_metrics)
        continue

    for detection in detections:
        # For DRISE we keep using the detector prediction itself as the target box.
        target_bbox = detection["bbox_polygon"]
        target_class = detection["class_id"]

        trace(
            f"drise start image={img_name} detection={detection['detection_index']} "
            f"class={detection['class_id']} label='{detection['label']}'"
        )
        saliency = explainer(
            x=tensor,
            target_class_indices=[target_class],
            target_bbox=target_bbox,
        )
        trace(
            f"drise end image={img_name} detection={detection['detection_index']} "
            f"masked_detector_calls={explainer.last_detector_calls}"
        )

        for _, saliency_map in saliency.items():
            heatmap_path = save_detection_heatmap(
                img_name=img_name,
                image_np=img_np,
                detection=detection,
                saliency_map=saliency_map,
                heatmaps_dir=args.heatmaps_dir,
            )
            image_metrics["heatmaps"].append(
                {
                    "detection_index": detection["detection_index"],
                    "class_id": detection["class_id"],
                    "class_name": detection["class_name"],
                    "confidence": detection["confidence"],
                    "label": detection["label"],
                    "bbox": detection["bbox"],
                    "bbox_normalized": detection["bbox_normalized"],
                    "masked_detector_calls": int(explainer.last_detector_calls),
                    "heatmap_image": heatmap_path,
                }
            )

    save_json(os.path.join(args.metrics_dir, f"{img_name}.json"), image_metrics)
