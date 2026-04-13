"""
xai_probe.py
------------
Prueba controlada de explicabilidad sobre 3 frames concretos.

Metodo  : EigenGradCAM (pytorch_grad_cam)
Capas   : [12, 17, 21]  (neck de YOLOv8n: C2f + cabeza de deteccion)
Clases  : person=0, car=2, dog=16
Max det : 3 (por frame, ordenadas por confianza descendente)
Salida  : results/xai_probe/{heatmaps, combined, bounding_boxes}/

Uso desde la raiz de xai_unified:
    .venv\\Scripts\\python.exe xai_probe.py
"""

import sys
from pathlib import Path

import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_ROOT / "src"))

# --- Configuracion ---------------------------------------------------------

FRAMES = [
    "frame_0006.jpg",
    "frame_0014.jpg",
    "frame_0029.jpg",
]
DATASET  = _ROOT / "data" / "images" / "dataset"
OUTPUT   = _ROOT / "results" / "xai_probe"
WEIGHTS  = "yolov8n.pt"
CLASSES  = {0, 2, 16}   # person, car, dog
MAX_DET  = 3
LAYERS   = [12, 17, 21]
METHOD   = "EigenGradCAM"
CONF     = 0.25

# ---------------------------------------------------------------------------


def filter_dets(detections: list, classes: set, max_det: int) -> list:
    """Filtra por clase y limita al top-N por confianza."""
    filtered = [d for d in detections if d["class_id"] in classes]
    filtered.sort(key=lambda d: d["confidence"], reverse=True)
    return filtered[:max_det]


def draw_boxes(img_bgr: np.ndarray, detections: list, colors: np.ndarray) -> np.ndarray:
    out = img_bgr.copy()
    for det in detections:
        x1, y1, x2, y2 = map(int, det["bbox"])
        color = tuple(int(c) for c in colors[det["class_id"]])
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(out, det["label"], (x1, max(y1 - 6, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
    return out


def main() -> None:
    import torch
    from gradcampp.YOLOv8_Explainer import yolov8_heatmap, letterbox

    device = torch.device("cpu")

    print(f"Metodo  : {METHOD}")
    print(f"Capas   : {LAYERS}")
    print(f"Clases  : person(0), car(2), dog(16)")
    print(f"Max det : {MAX_DET}  |  Conf: {CONF}")
    print(f"Modelo  : {WEIGHTS}")
    print()

    cam = yolov8_heatmap(
        weight=WEIGHTS,
        device=device,
        method=METHOD,
        layer=LAYERS,
        conf_threshold=CONF,
        ratio=0.02,
        show_box=True,
        renormalize=False,
    )

    out_heat = OUTPUT / "heatmaps"
    out_comb = OUTPUT / "combined"
    out_box  = OUTPUT / "bounding_boxes"
    for d in (out_heat, out_comb, out_box):
        d.mkdir(parents=True, exist_ok=True)

    for fname in FRAMES:
        img_path = DATASET / fname
        if not img_path.exists():
            print(f"[!] No encontrado: {img_path}")
            continue

        print(f"Procesando {fname} ...")
        result = cam.explain_image(str(img_path))

        if result is None:
            print(f"  -> sin resultado, saltando.")
            continue

        dets = filter_dets(result["metrics"]["detections"], CLASSES, MAX_DET)

        # Imagen base letterboxed (para capa de bboxes limpia)
        orig_bgr = cv2.imread(str(img_path))
        orig_lb  = letterbox(orig_bgr)[0]  # misma resolucion que usa el modelo

        # Heatmap puro (sin cajas)
        heatmap_bgr = cv2.cvtColor(np.array(result["heatmap_image"]), cv2.COLOR_RGB2BGR)

        # Combined = heatmap + cajas filtradas
        combined_bgr = draw_boxes(heatmap_bgr, dets, cam.colors)

        # Bboxes = imagen original + cajas filtradas
        boxes_bgr = draw_boxes(orig_lb, dets, cam.colors)

        stem = Path(fname).stem
        cv2.imwrite(str(out_heat / f"{stem}_heatmap.jpg"),  heatmap_bgr)
        cv2.imwrite(str(out_comb / f"{stem}_combined.jpg"), combined_bgr)
        cv2.imwrite(str(out_box  / f"{stem}_boxes.jpg"),    boxes_bgr)

        det_str = ", ".join(f"{d['class_name']}({d['confidence']:.2f})" for d in dets)
        print(f"  -> {len(dets)} detecciones: {det_str}")
        print(f"     heatmap  : {out_heat / f'{stem}_heatmap.jpg'}")
        print(f"     combined : {out_comb / f'{stem}_combined.jpg'}")
        print(f"     boxes    : {out_box  / f'{stem}_boxes.jpg'}")

    print()
    print(f"Listo. Salida en: {OUTPUT}")


if __name__ == "__main__":
    main()
