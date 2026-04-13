"""
detect_baseline.py
------------------
Validacion de deteccion base de YOLOv8 sobre una carpeta de imagenes.
No aplica ningun metodo de explicabilidad (sin CAM, sin D-RISE).

Uso desde la raiz de xai_unified:
    .venv/Scripts/python.exe detect_baseline.py
    .venv/Scripts/python.exe detect_baseline.py --weights yolov8s.pt --conf 0.25
    .venv/Scripts/python.exe detect_baseline.py --input data/images/dataset --weights yolov8n.pt
"""

import argparse
import csv
import sys
from pathlib import Path

VALID_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
_ROOT = Path(__file__).resolve().parent


def collect_images(folder: Path) -> list:
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in VALID_SUFFIXES
    )


def run(weights: str, input_dir: Path, output_dir: Path, conf: float, device: str, classes: list) -> None:
    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("Error: 'ultralytics' no esta instalado.")

    import cv2

    images = collect_images(input_dir)
    if not images:
        sys.exit(f"No se encontraron imagenes en {input_dir}")

    print(f"Modelo  : {weights}")
    print(f"Entrada : {input_dir}  ({len(images)} imagenes)")
    print(f"Salida  : {output_dir}")
    print(f"Conf    : {conf}  |  Device: {device}")
    print()

    img_out = output_dir / "images"
    img_out.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "detections.csv"

    model = YOLO(weights)
    names = model.names  # {int: str}

    rows = []
    for img_path in images:
        results = model.predict(
            source=str(img_path),
            conf=conf,
            device=device,
            classes=classes,
            verbose=False,
            save=False,
        )
        result = results[0]

        boxes = result.boxes
        n_det = len(boxes) if boxes is not None else 0

        if n_det == 0:
            rows.append({
                "frame": img_path.name,
                "n_detections": 0,
                "classes": "",
                "confidences": "",
                "bboxes_xyxy": "",
            })
            print(f"  {img_path.name}  ->  sin detecciones")
        else:
            cls_ids = boxes.cls.cpu().int().tolist()
            confs   = [round(float(c), 4) for c in boxes.conf.cpu().tolist()]
            xyxys   = [[round(float(v), 1) for v in box] for box in boxes.xyxy.cpu().tolist()]
            class_names = [names[c] for c in cls_ids]

            rows.append({
                "frame": img_path.name,
                "n_detections": n_det,
                "classes": "|".join(class_names),
                "confidences": "|".join(str(c) for c in confs),
                "bboxes_xyxy": "|".join(
                    f"[{b[0]},{b[1]},{b[2]},{b[3]}]" for b in xyxys
                ),
            })
            det_summary = "  ".join(
                f"{name}({conf:.2f})" for name, conf in zip(class_names, confs)
            )
            print(f"  {img_path.name}  ->  {n_det} det  |  {det_summary}")

        annotated = result.plot()
        cv2.imwrite(str(img_out / img_path.name), annotated)

    fieldnames = ["frame", "n_detections", "classes", "confidences", "bboxes_xyxy"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    total_det = sum(r["n_detections"] for r in rows)
    frames_with_det = sum(1 for r in rows if r["n_detections"] > 0)
    print()
    print(f"Resumen: {frames_with_det}/{len(images)} frames con detecciones  |  {total_det} detecciones totales")
    print(f"Imagenes anotadas : {img_out}")
    print(f"CSV               : {csv_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Deteccion base YOLOv8 sin explicabilidad")
    parser.add_argument(
        "--input", default=str(_ROOT / "data" / "images" / "dataset"),
        help="Carpeta de imagenes de entrada"
    )
    parser.add_argument(
        "--weights", default="yolov8n.pt",
        help="Pesos del modelo (ej: yolov8n.pt, yolov8s.pt)"
    )
    parser.add_argument(
        "--conf", type=float, default=0.25,
        help="Umbral de confianza minimo"
    )
    parser.add_argument(
        "--device", default="cpu",
        help="Dispositivo: cpu, cuda:0, etc."
    )
    parser.add_argument(
        "--output", default=str(_ROOT / "results" / "baseline_detection"),
        help="Carpeta de salida"
    )
    parser.add_argument(
        "--classes", default="0,2,16",
        help="IDs de clase COCO separados por coma (default: 0=person,2=car,16=dog)"
    )
    args = parser.parse_args()

    classes = [int(c.strip()) for c in args.classes.split(",")]

    run(
        weights=args.weights,
        input_dir=Path(args.input),
        output_dir=Path(args.output),
        conf=args.conf,
        device=args.device,
        classes=classes,
    )


if __name__ == "__main__":
    main()
