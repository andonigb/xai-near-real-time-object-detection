"""
Submuestra rápida para pruebas: selecciona 5 frames representativos por dataset
desde xai_unified/data/images/selected_dataset_{1,2} y los copia a
xai_unified/data/images/pruebas/.

Reutiliza las funciones de select_representative_frames.py (ResNet50 + PCA + KMeans
+ Elbow). Para esta submuestra fija k=5 (un representante por cluster, el más
cercano al centroide). El elbow/silhouette se calcula igualmente y se guarda como
referencia, pero no se usa para fijar k aquí (objetivo operativo: 5 frames/dataset).

Sobrescribe únicamente:
  - xai_unified/data/images/pruebas/<frame_name>.jpg  (los 10 frames seleccionados)
  - xai_unified/data/images/pruebas/selection.csv     (trazabilidad)
  - xai_unified/data/images/pruebas/elbow_<dataset>.png (referencia del elbow)
No borra otros ficheros que ya existan en pruebas/.
"""

from __future__ import annotations

import csv
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import KMeans

_SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPTS_DIR))

from select_representative_frames import (
    build_feature_extractor,
    compute_embeddings,
    k_analysis,
    list_frames,
    pick_best_k,
    plot_elbow,
)

PROJECT_ROOT = _SCRIPTS_DIR.parent
IMAGES_DIR = PROJECT_ROOT / "data" / "images"
OUT_DIR = IMAGES_DIR / "pruebas"
SOURCE_DIRS = [
    ("selected_dataset_1", IMAGES_DIR / "selected_dataset_1"),
    ("selected_dataset_2", IMAGES_DIR / "selected_dataset_2"),
]
K_TARGET = 5
RANDOM_STATE = 42


def select_one_per_cluster(embeddings: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, list[int]]:
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    labels = km.fit_predict(embeddings)
    centers = km.cluster_centers_
    dists = np.linalg.norm(embeddings - centers[labels], axis=1)

    selected = []
    for c in range(k):
        idxs = np.where(labels == c)[0]
        if len(idxs) == 0:
            continue
        best = idxs[np.argmin(dists[idxs])]
        selected.append(int(best))
    return labels, dists, selected


def main() -> int:
    missing = [name for name, p in SOURCE_DIRS if not p.is_dir()]
    if missing:
        print(f"ERROR: faltan carpetas fuente: {missing}")
        return 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")
    model = build_feature_extractor(device)

    rows = []
    for ds_name, ds_dir in SOURCE_DIRS:
        paths = list_frames(ds_dir)
        if len(paths) < K_TARGET:
            print(f"[{ds_name}] solo {len(paths)} imagenes (<{K_TARGET}); se omite")
            continue

        print(f"[{ds_name}] imagenes encontradas: {len(paths)}")
        embeddings = compute_embeddings(paths, model, device)

        df_k = k_analysis(embeddings)
        best_k_ref = pick_best_k(df_k)
        elbow_png = OUT_DIR / f"elbow_{ds_name}.png"
        plot_elbow(df_k, best_k_ref, elbow_png)
        print(f"[{ds_name}] elbow/silhouette best_k(referencia)={best_k_ref}; "
              f"k operativo={K_TARGET}")

        labels, dists, selected = select_one_per_cluster(embeddings, K_TARGET)

        for cluster_id, idx in enumerate(selected):
            src = paths[idx]
            dst = OUT_DIR / src.name
            shutil.copy2(src, dst)
            rows.append({
                "dataset_origen": ds_name,
                "frame_name_original": src.name,
                "frame_name_copiado": dst.name,
                "cluster_asignado": int(labels[idx]),
                "distancia_al_centroide": f"{float(dists[idx]):.6f}",
                "ruta_origen": str(src.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "ruta_destino": str(dst.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            })
            print(f"[{ds_name}] cluster {labels[idx]:>2} -> {src.name} "
                  f"(d={float(dists[idx]):.3f})")

    csv_path = OUT_DIR / "selection.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "dataset_origen", "frame_name_original", "frame_name_copiado",
            "cluster_asignado", "distancia_al_centroide",
            "ruta_origen", "ruta_destino",
        ])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSeleccionados: {len(rows)} frames")
    print(f"Carpeta destino: {OUT_DIR.relative_to(PROJECT_ROOT)}")
    print(f"Trazabilidad:  {csv_path.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
