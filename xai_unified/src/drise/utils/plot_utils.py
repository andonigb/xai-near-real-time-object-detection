import os

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

try:
    import cv2
except ImportError:  # pragma: no cover - optional runtime dependency
    cv2 = None


def _require_cv2():
    if cv2 is None:
        raise ImportError("OpenCV (cv2) is required for drawing and saving labeled visualizations.")


def _ensure_numpy_image(img):
    """
    Convert supported image inputs to an RGB uint8 NumPy array.
    """
    if isinstance(img, torch.Tensor):
        img_np = img.detach().cpu().numpy()
        if img_np.ndim == 4:
            img_np = img_np[0]
        if img_np.ndim == 3:
            img_np = img_np.transpose((1, 2, 0))
    elif not isinstance(img, np.ndarray):
        img_np = np.array(Image.open(img))
    else:
        img_np = np.array(img, copy=True)

    if img_np.ndim == 2:
        img_np = np.stack([img_np] * 3, axis=-1)
    if img_np.ndim == 3 and img_np.shape[2] == 4:
        img_np = img_np[:, :, :3]

    if img_np.dtype != np.uint8:
        max_value = float(np.max(img_np)) if img_np.size else 0.0
        if max_value <= 1.0:
            img_np = np.clip(img_np * 255.0, 0, 255).astype(np.uint8)
        else:
            img_np = np.clip(img_np, 0, 255).astype(np.uint8)

    return img_np


def _load_saliency_array(saliency_map):
    """
    Load a saliency map from disk or reuse the provided NumPy array.
    """
    saliency = np.load(saliency_map) if not isinstance(saliency_map, np.ndarray) else np.array(saliency_map, copy=True)
    saliency = np.squeeze(saliency).astype(np.float32)
    if saliency.ndim != 2:
        raise ValueError("The saliency map must be a 2D array after squeezing.")
    return saliency


def _coerce_bbox_to_xyxy(bbox):
    """
    Accept polygon vertices, xyxy arrays or dictionaries and normalize them to xyxy pixel coordinates.
    """
    if isinstance(bbox, dict):
        if "bbox" in bbox:
            return _coerce_bbox_to_xyxy(bbox["bbox"])
        if {"x1", "y1", "x2", "y2"}.issubset(bbox):
            return [bbox["x1"], bbox["y1"], bbox["x2"], bbox["y2"]]
        raise ValueError("Unsupported bounding box dictionary format.")

    if isinstance(bbox, np.ndarray):
        bbox = bbox.tolist()

    if len(bbox) == 4 and all(np.isscalar(value) for value in bbox):
        x1, y1, x2, y2 = bbox
        return [float(x1), float(y1), float(x2), float(y2)]

    points = np.asarray(bbox, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("Bounding boxes must be provided as xyxy or polygon vertices.")

    x_coords = points[:, 0]
    y_coords = points[:, 1]
    return [float(np.min(x_coords)), float(np.min(y_coords)), float(np.max(x_coords)), float(np.max(y_coords))]


def _default_color(index=0):
    palette = [
        (0, 255, 0),
        (255, 149, 0),
        (0, 200, 255),
        (255, 80, 80),
        (180, 80, 255),
        (255, 220, 0),
    ]
    return palette[int(index) % len(palette)]


def format_detection_label(class_name=None, class_id=None, confidence=None):
    """
    Build a short label to display on top of a predicted bounding box.
    """
    label_parts = []

    if class_name not in (None, ""):
        label_parts.append(str(class_name))
    elif class_id is not None:
        label_parts.append(f"class {class_id}")

    if confidence is not None:
        label_parts.append(f"{float(confidence):.2f}")

    return " ".join(label_parts) if label_parts else None


def _normalize_detection(bbox, label=None, color=None, index=0):
    """
    Normalize a detection entry to a standard dictionary used by the drawing helpers.
    """
    if isinstance(bbox, dict):
        xyxy_bbox = _coerce_bbox_to_xyxy(bbox)
        detection_label = bbox.get("label")
        if detection_label is None:
            detection_label = format_detection_label(
                class_name=bbox.get("class_name"),
                class_id=bbox.get("class_id"),
                confidence=bbox.get("confidence"),
            )
        detection_color = bbox.get("color", color)
    else:
        xyxy_bbox = _coerce_bbox_to_xyxy(bbox)
        detection_label = label
        detection_color = color

    if detection_color is None:
        detection_color = _default_color(index)

    return {
        "bbox": xyxy_bbox,
        "label": detection_label,
        "color": tuple(int(channel) for channel in detection_color),
    }


def draw_bboxes_on_image(img, detections, line_thickness=None, font_scale=None):
    """
    Draw clean predicted bounding boxes and labels directly on an RGB image.
    """
    _require_cv2()

    image = _ensure_numpy_image(img)
    output = np.array(image, copy=True)
    height, width = output.shape[:2]

    thickness = line_thickness if line_thickness is not None else max(2, min(height, width) // 250)
    text_scale = font_scale if font_scale is not None else max(0.5, min(height, width) / 900.0)

    for index, detection in enumerate(detections):
        normalized_detection = _normalize_detection(detection, index=index)
        x1, y1, x2, y2 = normalized_detection["bbox"]
        x1 = int(np.clip(round(x1), 0, max(width - 1, 0)))
        y1 = int(np.clip(round(y1), 0, max(height - 1, 0)))
        x2 = int(np.clip(round(x2), 0, max(width - 1, 0)))
        y2 = int(np.clip(round(y2), 0, max(height - 1, 0)))
        color = normalized_detection["color"]

        cv2.rectangle(output, (x1, y1), (x2, y2), color, thickness)

        label = normalized_detection["label"]
        if not label:
            continue

        (text_width, text_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, text_scale, thickness)
        text_x = min(x1, max(width - text_width - 8, 0))

        text_box_top = y1 - text_height - baseline - 8
        if text_box_top < 0:
            text_box_top = min(y2 + 8, max(height - text_height - baseline - 8, 0))

        text_box_bottom = min(text_box_top + text_height + baseline + 8, height)
        text_box_right = min(text_x + text_width + 8, width)

        cv2.rectangle(
            output,
            (text_x, text_box_top),
            (text_box_right, text_box_bottom),
            color,
            thickness=-1,
        )
        cv2.putText(
            output,
            label,
            (text_x + 4, min(text_box_bottom - baseline - 4, height - 1)),
            cv2.FONT_HERSHEY_SIMPLEX,
            text_scale,
            (255, 255, 255),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )

    return output


def save_image(img, save_to):
    """
    Save an RGB NumPy image to disk.
    """
    _require_cv2()

    image = _ensure_numpy_image(img)
    output_dir = os.path.dirname(save_to)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    cv2.imwrite(save_to, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    return save_to


def overlay_heatmap_on_image(img, saliency_map, alpha=0.45, detections=None, line_thickness=None, font_scale=None):
    """
    Overlay a saliency map on top of the original image and optionally draw predicted detector boxes.
    """
    _require_cv2()

    image = _ensure_numpy_image(img)
    saliency = _load_saliency_array(saliency_map)
    height, width = image.shape[:2]

    if saliency.shape != (height, width):
        saliency = cv2.resize(saliency, (width, height), interpolation=cv2.INTER_LINEAR)

    saliency = saliency - float(np.min(saliency))
    max_value = float(np.max(saliency))
    if max_value > 0:
        saliency = saliency / max_value

    heatmap_uint8 = np.clip(saliency * 255.0, 0, 255).astype(np.uint8)
    heatmap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(image, 1.0 - alpha, heatmap_rgb, alpha, 0.0)

    if detections:
        overlay = draw_bboxes_on_image(
            overlay,
            detections=detections,
            line_thickness=line_thickness,
            font_scale=font_scale,
        )

    return overlay


def compose_visualization_strip(images, titles=None, separator=12, background_color=(255, 255, 255)):
    """
    Compose multiple RGB images in a single horizontal strip with optional titles.
    """
    _require_cv2()

    prepared_images = [_ensure_numpy_image(image) for image in images]
    if not prepared_images:
        raise ValueError("At least one image is required to compose a visualization strip.")

    max_height = max(image.shape[0] for image in prepared_images)
    title_band_height = 36 if titles is not None else 0
    strip_images = []

    for index, image in enumerate(prepared_images):
        height, width = image.shape[:2]
        canvas = np.full((max_height + title_band_height, width, 3), background_color, dtype=np.uint8)
        start_y = title_band_height + (max_height - height) // 2
        canvas[start_y:start_y + height, :width] = image

        if titles is not None and index < len(titles) and titles[index]:
            cv2.putText(
                canvas,
                str(titles[index]),
                (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (40, 40, 40),
                2,
                cv2.LINE_AA,
            )

        strip_images.append(canvas)

    separator_image = np.full(
        (max_height + title_band_height, separator, 3),
        background_color,
        dtype=np.uint8,
    )

    composed = strip_images[0]
    for image in strip_images[1:]:
        composed = np.concatenate((composed, separator_image, image), axis=1)

    return composed


def plot_saliency_map(img_name, saliency_map_path):
    """
    Plots the saliency map for a given image name.

    Parameters:
    - img_name: Name of the image to plot the saliency map for.
    - saliency_map_path: Path to the saliency map npy file.
    """
    saliency = np.load(saliency_map_path)

    plt.figure(figsize=(5, 5))
    plt.imshow(saliency, cmap='jet', alpha=0.5)
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.title(f'Saliency Map for {img_name}')
    plt.axis('off')
    plt.show()


def plot_image_with_bboxes(
    img_np,
    bboxes,
    title=None,
    save_to=None,
    labels=None,
    colors=None,
    show=True,
    return_image=False,
    line_thickness=None,
    font_scale=None,
):
    """
    Plot or save an image with bounding boxes.

    Parameters:
    - img_np: NumPy array or tensor representing the image.
    - bboxes: List of bounding boxes. Each element can be polygon vertices, xyxy coordinates or a detection dictionary.
    - labels: Optional list of labels associated with each bounding box.
    - colors: Optional list of RGB colors associated with each bounding box.
    """
    if cv2 is None and not return_image and labels is None and colors is None and all(not isinstance(bbox, dict) for bbox in bboxes):
        if isinstance(img_np, torch.Tensor):
            img_np = img_np.cpu().numpy().transpose((1, 2, 0))

        plt.imshow(img_np)
        for bbox in bboxes:
            polygon = plt.Polygon(bbox, closed=True, edgecolor='r', linewidth=2, fill=None)
            plt.gca().add_patch(polygon)

        plt.title(title if title is not None else "Image with Bounding Boxes")
        plt.axis('off')
        if save_to is not None:
            plt.savefig(fname=save_to)
        plt.show()
        return None

    detections = []
    for index, bbox in enumerate(bboxes):
        label = labels[index] if labels is not None and index < len(labels) else None
        color = colors[index] if colors is not None and index < len(colors) else None
        detections.append(_normalize_detection(bbox, label=label, color=color, index=index))

    annotated_image = draw_bboxes_on_image(
        img_np,
        detections=detections,
        line_thickness=line_thickness,
        font_scale=font_scale,
    ) if detections else _ensure_numpy_image(img_np)

    if save_to is not None:
        save_image(annotated_image, save_to)

    if show:
        plt.figure(figsize=(5, 5))
        plt.imshow(annotated_image)
        plt.title(title if title is not None else "Image with Bounding Boxes")
        plt.axis('off')
        plt.tight_layout()
        plt.show()

    if return_image:
        return annotated_image
    return None


def plot_saliency_on_image(height, width, saliency_map, img, img_name='img_name', target_class_id=0):
    """
    Plots the saliency map overlaid on the original image.

    Parameters:
    - height, width: Dimensions to which the original image is resized.
    - img_path: Path to the original image.
    - img_name: Name of the image to plot the saliency map for.
    - saliency_map_path: Path to the saliency map npy file.
    - target_class_id: ID of the class we are interested to plot the saliency maps for.
    """
    if not isinstance(saliency_map, np.ndarray):
        saliency = np.load(saliency_map)
    else:
        saliency = saliency_map

    if not isinstance(img, np.ndarray):
        original_img = Image.open(img)
        resized_img = original_img.resize((width, height), Image.LANCZOS)
        img_np = np.array(resized_img)
    else:
        img_np = img

    plt.figure(figsize=(5, 5))
    plt.title(f'Saliency Map for {img_name} and target class id:{target_class_id}')
    plt.imshow(img_np)
    plt.axis('off')
    plt.imshow(saliency, cmap='jet', alpha=0.5)
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.show()


def plot_saliency_and_targetbb_on_image(
    height,
    width,
    saliency_map,
    img,
    img_name='img_name',
    target_class_id=0,
    target_bbox=None,
    figsize=None,
    display_title=True,
    save_to=None,
    predicted_bboxes=None,
    predicted_labels=None,
    show=True,
    return_image=False,
    alpha=0.5,
):
    """
    Plot a saliency map over the original image and optionally draw the predicted detector boxes.

    Parameters:
    - predicted_bboxes: Optional list of predicted bounding boxes. Each element can be polygon vertices, xyxy coordinates or a detection dictionary.
    - predicted_labels: Optional list of labels associated with predicted_bboxes.
    - return_image: If True, returns the composed RGB image.
    """
    saliency = _load_saliency_array(saliency_map)

    if not isinstance(img, np.ndarray):
        original_img = Image.open(img)
        resized_img = original_img.resize((width, height), Image.LANCZOS)
        img_np = np.array(resized_img)
    else:
        img_np = _ensure_numpy_image(img)

    detections = []
    if predicted_bboxes is not None:
        for index, bbox in enumerate(predicted_bboxes):
            label = predicted_labels[index] if predicted_labels is not None and index < len(predicted_labels) else None
            detections.append(_normalize_detection(bbox, label=label, index=index))
    elif target_bbox is not None:
        detections.append(
            _normalize_detection(
                {
                    "bbox": target_bbox,
                    "label": format_detection_label(class_id=target_class_id),
                }
            )
        )

    if save_to is not None or return_image or predicted_bboxes is not None:
        overlay_image = overlay_heatmap_on_image(
            img_np,
            saliency,
            alpha=alpha,
            detections=detections if detections else None,
        )

        if save_to is not None:
            save_image(overlay_image, save_to)

        if show:
            plt.figure(figsize=figsize if figsize is not None else (5, 5))
            if display_title:
                plt.title(f'Saliency Map for {img_name} and target class id:{target_class_id}')
            plt.imshow(overlay_image)
            plt.axis('off')
            plt.tight_layout()
            plt.show()

        if return_image:
            return overlay_image
        return None

    fig, ax = plt.subplots(figsize=figsize if figsize is not None else (5, 5))

    if display_title:
        plt.title(f'Saliency Map for {img_name} and target class id:{target_class_id}')
    ax.imshow(img_np)
    ax.axis('off')
    saliency_plot = ax.imshow(saliency, cmap='jet', alpha=0.5)

    if target_bbox is not None:
        polygon = plt.Polygon(target_bbox, closed=True, edgecolor='r', linewidth=2, fill=False)
        ax.add_patch(polygon)

    plt.colorbar(saliency_plot, ax=ax, fraction=0.046, pad=0.04, shrink=0.65)

    if save_to is not None:
        plt.savefig(fname=save_to)
    plt.tight_layout()
    plt.show()
