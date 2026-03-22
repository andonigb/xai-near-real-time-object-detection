import math
import os
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import torch
from PIL import Image
from pytorch_grad_cam import (EigenCAM, EigenGradCAM, GradCAM, GradCAMPlusPlus,
                              HiResCAM, LayerCAM, RandomCAM, XGradCAM)
from pytorch_grad_cam.utils.image import scale_cam_image, show_cam_on_image
from ultralytics.nn.tasks import attempt_load_weights
from ultralytics.utils.ops import non_max_suppression

from drise.utils.plot_utils import draw_bboxes_on_image, format_detection_label

from .utils import letterbox


CAM_METHODS = {
    "EigenCAM": EigenCAM,
    "EigenGradCAM": EigenGradCAM,
    "GradCAM": GradCAM,
    "GradCAMPlusPlus": GradCAMPlusPlus,
    "HiResCAM": HiResCAM,
    "LayerCAM": LayerCAM,
    "RandomCAM": RandomCAM,
    "XGradCAM": XGradCAM,
}


class ActivationsAndGradients:
    """Class for extracting activations and registering gradients."""

    def __init__(
        self,
        model: torch.nn.Module,
        target_layers: List[torch.nn.Module],
        reshape_transform: Optional[callable],
    ) -> None:  # type: ignore
        self.model = model
        self.gradients = []
        self.activations = []
        self.reshape_transform = reshape_transform
        self.handles = []
        for target_layer in target_layers:
            self.handles.append(target_layer.register_forward_hook(self.save_activation))
            # Because of https://github.com/pytorch/pytorch/issues/61519,
            # we do not use backward hooks directly to record gradients.
            self.handles.append(target_layer.register_forward_hook(self.save_gradient))

    def save_activation(
        self,
        module: torch.nn.Module,
        input: Union[torch.Tensor, Tuple[torch.Tensor, ...]],
        output: torch.Tensor,
    ) -> None:
        activation = output
        if self.reshape_transform is not None:
            activation = self.reshape_transform(activation)
        self.activations.append(activation.cpu().detach())

    def save_gradient(
        self,
        module: torch.nn.Module,
        input: Union[torch.Tensor, Tuple[torch.Tensor, ...]],
        output: torch.Tensor,
    ) -> None:
        if not hasattr(output, "requires_grad") or not output.requires_grad:
            return

        def _store_grad(grad: torch.Tensor) -> None:
            if self.reshape_transform is not None:
                grad = self.reshape_transform(grad)
            self.gradients = [grad.cpu().detach()] + self.gradients

        output.register_hook(_store_grad)

    def post_process(self, result: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Sort raw detector candidates by class score before building the CAM target.

        This keeps the target differentiable because it operates on the raw detector
        output, not on the post-NMS boxes used only for visualization.
        """
        logits_ = result[:, 4:]
        boxes_ = result[:, :4]
        indices = torch.argsort(logits_.max(1)[0][0], descending=True)
        sorted_logits = torch.transpose(logits_[0], dim0=0, dim1=1)[indices]
        sorted_boxes = torch.transpose(boxes_[0], dim0=0, dim1=1)[indices]
        return sorted_logits, sorted_boxes

    def __call__(self, x: torch.Tensor) -> List[List[torch.Tensor]]:
        self.gradients = []
        self.activations = []
        model_output = self.model(x)
        post_result, pre_post_boxes = self.post_process(model_output[0])
        return [[post_result, pre_post_boxes]]

    def release(self) -> None:
        for handle in self.handles:
            handle.remove()


class yolov8_target(torch.nn.Module):
    """
    Build a scalar target for CAM from raw YOLO detector outputs.

    `target_mode` controls how many detections participate in the target:
    - `top1`: explain the single strongest detection
    - `topk`: explain the top-k detections
    - `top_ratio`: explain the top fraction of detections above threshold
    - `all`: explain every detection above threshold
    """

    def __init__(self, output_type, conf, ratio, target_mode="top1", topk=1) -> None:
        super().__init__()
        self.output_type = output_type
        self.conf = conf
        self.ratio = ratio
        self.target_mode = target_mode
        self.topk = max(1, int(topk))
        self.last_total_candidates = 0
        self.last_valid_count = 0
        self.last_selected_count = 0
        self.last_selected_scores: List[float] = []

    def _select_indices(self, scores: torch.Tensor) -> torch.Tensor:
        valid_indices = torch.nonzero(scores >= self.conf, as_tuple=False).flatten()
        self.last_total_candidates = int(scores.numel())
        self.last_valid_count = int(valid_indices.numel())

        if valid_indices.numel() == 0:
            return valid_indices

        if self.target_mode == "all":
            return valid_indices
        if self.target_mode == "top1":
            return valid_indices[:1]
        if self.target_mode == "topk":
            return valid_indices[: self.topk]
        if self.target_mode == "top_ratio":
            ratio_count = max(1, int(math.ceil(valid_indices.numel() * self.ratio)))
            return valid_indices[:ratio_count]
        raise ValueError(f"Unsupported target_mode: {self.target_mode}")

    def forward(self, data):
        post_result, pre_post_boxes = data
        scores = post_result.max(dim=1).values
        selected_indices = self._select_indices(scores)
        self.last_selected_count = int(selected_indices.numel())
        self.last_selected_scores = [
            float(scores[index].detach().cpu())
            for index in selected_indices
        ]

        if selected_indices.numel() == 0:
            return post_result.sum() * 0.0

        result = []
        for index in selected_indices.tolist():
            if self.output_type in {"class", "all"}:
                result.append(post_result[index].max())
            if self.output_type in {"box", "all"}:
                for coord_index in range(4):
                    result.append(pre_post_boxes[index, coord_index])
        return torch.stack(result).sum()


class yolov8_heatmap:
    """
    Grad-CAM / Grad-CAM++ helper for YOLOv8 detection models.

    The detector boxes shown in the output come from the detector itself after NMS.
    The CAM target is selected from raw detector outputs so gradients still flow.
    """

    def __init__(
        self,
        weight: str,
        device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        method="EigenGradCAM",
        layer=None,
        conf_threshold=0.25,
        ratio=0.02,
        show_box=True,
        renormalize=False,
        input_size=None,
        backward_type="class",
        target_mode="top1",
        topk=1,
        verbose=False,
    ) -> None:
        if layer is None:
            layer = [15, 18, 21]

        self.device = device if isinstance(device, torch.device) else torch.device(device)
        self.weight = weight
        self.method_name = method
        self.layer_indices = list(layer)
        self.conf_threshold = float(conf_threshold)
        self.ratio = float(ratio)
        self.show_box = bool(show_box)
        self.renormalize = bool(renormalize)
        self.input_size = input_size
        self.backward_type = backward_type
        self.target_mode = target_mode
        self.topk = max(1, int(topk))
        self.verbose = bool(verbose)

        ckpt = torch.load(weight, map_location="cpu")
        self.model_names = ckpt["model"].names
        self.model = attempt_load_weights(weight, self.device)
        if self.verbose:
            self.model.info()
        for parameter in self.model.parameters():
            parameter.requires_grad_(True)
        self.model.eval()

        self.target = yolov8_target(
            backward_type,
            self.conf_threshold,
            self.ratio,
            target_mode=target_mode,
            topk=self.topk,
        )
        self.target_layers = [self.model.model[layer_index] for layer_index in self.layer_indices]

        if self.method_name not in CAM_METHODS:
            raise ValueError(f"Unsupported CAM method: {self.method_name}")
        self.method = CAM_METHODS[self.method_name](
            self.model,
            self.target_layers,
            use_cuda=self.device.type == "cuda",
        )
        self.method.activations_and_grads = ActivationsAndGradients(
            self.model,
            self.target_layers,
            None,
        )

        self.colors = np.random.uniform(
            0, 255, size=(len(self.model_names), 3)
        ).astype(int)

    def post_process(self, result):
        """
        Perform non-maximum suppression on the detections and process results.
        """
        processed_result = non_max_suppression(
            result,
            conf_thres=self.conf_threshold,
            iou_thres=0.45,
        )

        if len(processed_result) == 0 or processed_result[0].numel() == 0:
            return torch.empty(0, 6)

        detections = processed_result[0]
        mask = detections[:, 4] >= self.conf_threshold
        return detections[mask]

    def draw_detections(self, box, color, name, img):
        """
        Legacy local drawing helper kept for compatibility.
        The runtime path now reuses D-RISE shared visualization helpers instead.
        """
        xmin, ymin, xmax, ymax = map(int, box[:4])
        cv2.rectangle(img, (xmin, ymin), (xmax, ymax), tuple(int(x) for x in color), 2)
        cv2.putText(
            img,
            name,
            (xmin, ymin - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            tuple(int(x) for x in color),
            2,
            lineType=cv2.LINE_AA,
        )
        return img

    def _prepare_base_image(self, img_path):
        """
        Load the image used for Grad-CAM++ and align it with the D-RISE visualization base.

        If `input_size` is provided, detector predictions, CAM overlays and detector boxes are all
        computed on exactly the same resized image. This avoids box/heatmap misalignment when
        comparing Grad-CAM / Grad-CAM++ against D-RISE.
        """
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            raise FileNotFoundError(f"Could not read image: {img_path}")

        if self.input_size is not None:
            target_height, target_width = self.input_size
            img_bgr = cv2.resize(
                img_bgr,
                (int(target_width), int(target_height)),
                interpolation=cv2.INTER_LINEAR,
            )
        else:
            img_bgr = letterbox(img_bgr)[0]

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_float = np.float32(img_rgb) / 255.0
        return img_rgb, img_float

    def _build_detector_detections(self, pred):
        """
        Convert detector predictions to the shared visualization format used by D-RISE.
        """
        detections = []
        if pred is None or len(pred) == 0:
            return detections

        for detection in pred.cpu().detach().numpy():
            class_index = int(detection[5])
            confidence = float(detection[4])
            detections.append(
                {
                    "bbox": detection[:4].tolist(),
                    "class_id": class_index,
                    "class_name": self.model_names[class_index],
                    "confidence": confidence,
                    "label": format_detection_label(
                        class_name=self.model_names[class_index],
                        confidence=confidence,
                    ),
                    "color": self.colors[class_index].tolist(),
                }
            )
        return detections

    def _select_target_detections(self, detector_detections):
        """
        Mirror the CAM selection policy on post-NMS detector boxes for metrics/reporting.
        """
        if not detector_detections:
            return []

        ordered_detections = sorted(
            detector_detections,
            key=lambda detection: detection["confidence"],
            reverse=True,
        )
        if self.target_mode == "all":
            return ordered_detections
        if self.target_mode == "top1":
            return ordered_detections[:1]
        if self.target_mode == "topk":
            return ordered_detections[: self.topk]
        if self.target_mode == "top_ratio":
            ratio_count = max(1, int(math.ceil(len(ordered_detections) * self.ratio)))
            return ordered_detections[:ratio_count]
        raise ValueError(f"Unsupported target_mode: {self.target_mode}")

    def _compute_bbox_energy_metrics(self, grayscale_cam, selected_detections):
        """
        Simple reproducible metric: normalized CAM energy inside the selected detector bbox set.
        """
        normalized_cam = np.asarray(scale_cam_image(grayscale_cam), dtype=np.float32)
        if normalized_cam.ndim == 3:
            normalized_cam = normalized_cam[0]

        metrics = {
            "cam_total_energy": float(normalized_cam.sum()),
            "selected_bbox_area_ratio": 0.0,
            "cam_energy_inside_bbox_ratio": 0.0,
            "cam_energy_outside_bbox_ratio": 0.0,
            "cam_energy_concentration_gain": 0.0,
        }
        if not selected_detections or metrics["cam_total_energy"] <= 0.0:
            return metrics

        height, width = normalized_cam.shape[:2]
        bbox_mask = np.zeros((height, width), dtype=bool)
        for detection in selected_detections:
            x1, y1, x2, y2 = [int(round(value)) for value in detection["bbox"]]
            x1 = max(0, min(x1, width - 1))
            y1 = max(0, min(y1, height - 1))
            x2 = max(0, min(x2, width))
            y2 = max(0, min(y2, height))
            if x2 <= x1 or y2 <= y1:
                continue
            bbox_mask[y1:y2, x1:x2] = True

        if not bbox_mask.any():
            return metrics

        inside_energy = float(normalized_cam[bbox_mask].sum())
        total_energy = metrics["cam_total_energy"]
        area_ratio = float(bbox_mask.mean())
        inside_ratio = inside_energy / total_energy
        metrics["selected_bbox_area_ratio"] = area_ratio
        metrics["cam_energy_inside_bbox_ratio"] = inside_ratio
        metrics["cam_energy_outside_bbox_ratio"] = max(0.0, 1.0 - inside_ratio)
        metrics["cam_energy_concentration_gain"] = (
            inside_ratio / area_ratio if area_ratio > 0.0 else 0.0
        )
        return metrics

    def get_config_summary(self) -> Dict[str, Union[str, int, float, bool, List[int]]]:
        return {
            "cam_method": self.method_name,
            "cam_layers": list(self.layer_indices),
            "cam_conf_threshold": float(self.conf_threshold),
            "cam_ratio": float(self.ratio),
            "cam_backward_type": self.backward_type,
            "cam_target_mode": self.target_mode,
            "cam_topk": int(self.topk),
            "cam_show_box": bool(self.show_box),
            "cam_renormalize": bool(self.renormalize),
        }

    def explain_image(self, img_path):
        """
        Generate the visualization and metadata for a single image.
        """
        # The detector boxes drawn later come from the detector after NMS, not from the CAM map.
        base_image_rgb, img = self._prepare_base_image(img_path)

        tensor = (
            torch.from_numpy(np.transpose(img, axes=[2, 0, 1]))
            .unsqueeze(0)
            .to(self.device)
        )

        try:
            grayscale_cam = self.method(tensor, [self.target])
        except AttributeError as error:
            print(error)
            return None

        grayscale_cam = grayscale_cam[0, :]

        # Detector predictions for bbox drawing/metrics are obtained from the real detector output.
        with torch.no_grad():
            pred1 = self.model(tensor)[0]
            pred = non_max_suppression(
                pred1,
                conf_thres=self.conf_threshold,
                iou_thres=0.45,
            )[0]
        detector_detections = self._build_detector_detections(pred)
        selected_detections = self._select_target_detections(detector_detections)

        if self.renormalize:
            cam_image = self.renormalize_cam(
                pred[:, :4].cpu().detach().numpy().astype(np.int32)
                if len(pred) > 0
                else np.empty((0, 4), dtype=np.int32),
                img,
                grayscale_cam,
            )
        else:
            normalized_cam = np.asarray(scale_cam_image(grayscale_cam), dtype=np.float32)
            if normalized_cam.ndim == 3:
                normalized_cam = normalized_cam[0]
            cam_image = show_cam_on_image(img, normalized_cam, use_rgb=True)

        detections_image = (
            draw_bboxes_on_image(base_image_rgb, detector_detections)
            if self.show_box and detector_detections
            else base_image_rgb
        )
        heatmap_image = (
            draw_bboxes_on_image(cam_image, detector_detections)
            if self.show_box and detector_detections
            else cam_image
        )

        metrics = self._compute_bbox_energy_metrics(grayscale_cam, selected_detections)
        metrics.update(
            {
                "image_path": img_path,
                "image_height": int(base_image_rgb.shape[0]),
                "image_width": int(base_image_rgb.shape[1]),
                "detector_total_detections": int(len(detector_detections)),
                "selected_detector_detections": int(len(selected_detections)),
                "selected_detector_labels": [detection["label"] for detection in selected_detections],
                "selected_detector_confidences": [
                    float(detection["confidence"]) for detection in selected_detections
                ],
                # Raw candidate counts explain how much signal dilution the CAM target sees.
                "raw_total_candidates": int(self.target.last_total_candidates),
                "raw_candidates_above_threshold": int(self.target.last_valid_count),
                "raw_selected_candidates": int(self.target.last_selected_count),
                "raw_selected_scores": list(self.target.last_selected_scores),
            }
        )

        return {
            "image": Image.fromarray(heatmap_image),
            "bounding_boxes_image": Image.fromarray(detections_image),
            "heatmap_image": Image.fromarray(heatmap_image),
            "config": self.get_config_summary(),
            "metrics": metrics,
        }

    def renormalize_cam_in_bounding_boxes(
        self,
        boxes: np.ndarray,  # type: ignore
        image_float_np: np.ndarray,  # type: ignore
        grayscale_cam: np.ndarray,  # type: ignore
    ) -> np.ndarray:
        """
        Normalize the CAM to be in the range [0, 1] inside every bounding box.
        """
        renormalized_cam = np.zeros(grayscale_cam.shape, dtype=np.float32)
        for x1, y1, x2, y2 in boxes:
            x1, y1 = max(x1, 0), max(y1, 0)
            x2 = min(grayscale_cam.shape[1] - 1, x2)
            y2 = min(grayscale_cam.shape[0] - 1, y2)
            renormalized_cam[y1:y2, x1:x2] = scale_cam_image(
                grayscale_cam[y1:y2, x1:x2].copy()
            )
        renormalized_cam = scale_cam_image(renormalized_cam)
        eigencam_image_renormalized = show_cam_on_image(
            image_float_np,
            renormalized_cam,
            use_rgb=True,
        )
        return eigencam_image_renormalized

    def renormalize_cam(self, boxes, image_float_np, grayscale_cam):
        """Normalize the CAM to be in the range [0, 1] across the entire image."""
        renormalized_cam = scale_cam_image(grayscale_cam)
        eigencam_image_renormalized = show_cam_on_image(
            image_float_np,
            renormalized_cam,
            use_rgb=True,
        )
        return eigencam_image_renormalized

    def process(self, img_path):
        result = self.explain_image(img_path)
        return None if result is None else result["image"]

    def __call__(self, img_path):
        """
        Generate CAM visualizations for one or more images.
        """
        if os.path.isdir(img_path):
            image_list = []
            valid_suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
            for img_path_ in sorted(os.listdir(img_path)):
                current_path = os.path.join(img_path, img_path_)
                if not os.path.isfile(current_path):
                    continue
                if os.path.splitext(img_path_)[1].lower() not in valid_suffixes:
                    continue
                img_pil = self.process(current_path)
                image_list.append(img_pil)
            return image_list
        return [self.process(img_path)]

    def release(self) -> None:
        if hasattr(self.method, "activations_and_grads"):
            self.method.activations_and_grads.release()
