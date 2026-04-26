# pip install torch torchvision scikit-learn pandas openpyxl matplotlib pillow
"""
Selección de frames representativos por dataset mediante embeddings (ResNet50)
+ K-means + PCA(2D). Genera Excel, gráficos elbow/PCA y copia los frames
seleccionados a data/images/selected_dataset_*/.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

# ----------------------------- Configuración ------------------------------- #
TARGET_FRAMES_PER_DATASET = 30
USE_DIVERSE_SELECTION = True
K_MIN = 2
K_MAX = 10
RANDOM_STATE = 42
BATCH_SIZE = 16
VALID_EXTS = {".jpg", ".jpeg", ".png"}

# Rutas relativas a la raíz del proyecto (xai_unified/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
IMAGES_DIR = PROJECT_ROOT / "data" / "images"
DATASETS = ["dataset_1", "dataset_2"]

# --------------------------------------------------------------------------- #


class FramesDataset(Dataset):
    def __init__(self, paths: list[Path], transform):
        self.paths = paths
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(img), idx


def build_feature_extractor(device: torch.device) -> nn.Module:
    weights = models.ResNet50_Weights.DEFAULT
    model = models.resnet50(weights=weights)
    model.fc = nn.Identity()  # quitar capa clasificadora -> embedding 2048-d
    model.eval().to(device)
    return model


def list_frames(dataset_dir: Path) -> list[Path]:
    if not dataset_dir.is_dir():
        return []
    frames = [p for p in dataset_dir.iterdir() if p.suffix.lower() in VALID_EXTS]
    return sorted(frames, key=lambda p: p.name)


@torch.no_grad()
def compute_embeddings(paths: list[Path], model: nn.Module, device: torch.device) -> np.ndarray:
    tfm = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    ds = FramesDataset(paths, tfm)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    feats = np.zeros((len(paths), 2048), dtype=np.float32)
    for batch, idxs in loader:
        batch = batch.to(device, non_blocking=True)
        out = model(batch).cpu().numpy()
        for i, idx in enumerate(idxs.tolist()):
            feats[idx] = out[i]
    return feats


def k_analysis(embeddings: np.ndarray) -> pd.DataFrame:
    n = len(embeddings)
    k_max = min(K_MAX, n - 1)
    k_min = min(K_MIN, k_max)
    rows = []
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = km.fit_predict(embeddings)
        sil = silhouette_score(embeddings, labels) if k >= 2 and len(set(labels)) > 1 else float("nan")
        rows.append({"k": k, "inertia": float(km.inertia_), "silhouette_score": float(sil)})
    return pd.DataFrame(rows)


def pick_best_k(df_k: pd.DataFrame) -> int:
    valid = df_k.dropna(subset=["silhouette_score"])
    if valid.empty:
        return int(df_k["k"].iloc[0])
    return int(valid.loc[valid["silhouette_score"].idxmax(), "k"])


def plot_elbow(df_k: pd.DataFrame, best_k: int, out_path: Path) -> None:
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(df_k["k"], df_k["inertia"], "o-", color="tab:blue", label="Inertia")
    ax1.set_xlabel("k")
    ax1.set_ylabel("Inertia", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")

    ax2 = ax1.twinx()
    ax2.plot(df_k["k"], df_k["silhouette_score"], "s--", color="tab:orange", label="Silhouette")
    ax2.set_ylabel("Silhouette", color="tab:orange")
    ax2.tick_params(axis="y", labelcolor="tab:orange")

    ax1.axvline(best_k, color="green", linestyle=":", label=f"best k = {best_k}")
    fig.suptitle(f"Elbow / Silhouette - best k = {best_k}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def diverse_selection(embeddings: np.ndarray, target: int) -> list[int]:
    """Farthest-first traversal. Devuelve índices en orden de selección."""
    n = len(embeddings)
    target = min(target, n)

    # Frame inicial: el más cercano al centroide global
    global_center = embeddings.mean(axis=0, keepdims=True)
    dist_to_center = np.linalg.norm(embeddings - global_center, axis=1)
    first = int(np.argmin(dist_to_center))

    selected = [first]
    # min_dist[i] = distancia mínima de i al conjunto seleccionado
    min_dist = np.linalg.norm(embeddings - embeddings[first], axis=1)

    while len(selected) < target:
        # excluir ya seleccionados poniendo su distancia a -inf
        masked = min_dist.copy()
        masked[selected] = -np.inf
        nxt = int(np.argmax(masked))
        selected.append(nxt)
        new_d = np.linalg.norm(embeddings - embeddings[nxt], axis=1)
        min_dist = np.minimum(min_dist, new_d)

    return selected


def plot_pca(
    pca_xy: np.ndarray,
    labels: np.ndarray,
    selected_idx: list[int],
    frame_names: list[str],
    best_k: int,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 7))
    cmap = plt.get_cmap("tab10")
    for c in range(best_k):
        mask = labels == c
        ax.scatter(pca_xy[mask, 0], pca_xy[mask, 1],
                   color=cmap(c % 10), s=25, alpha=0.55, label=f"cluster {c}")

    if selected_idx:
        idxs = list(selected_idx)
        ax.scatter(pca_xy[idxs, 0], pca_xy[idxs, 1],
                   facecolors="none", edgecolors="black", s=140, linewidths=1.6,
                   label="selected (diverse)")
        if len(selected_idx) <= 40:
            for i in selected_idx:
                ax.annotate(frame_names[i], (pca_xy[i, 0], pca_xy[i, 1]),
                            fontsize=6, xytext=(3, 3), textcoords="offset points")

    ax.set_title(f"PCA 2D + K-means (k={best_k}) | seleccionados={len(selected_idx)}")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def process_dataset(name: str, model: nn.Module, device: torch.device) -> dict:
    summary = {"dataset": name, "status": "ok", "outputs": [], "selected": []}
    dataset_dir = IMAGES_DIR / name
    paths = list_frames(dataset_dir)

    if not paths:
        print(f"[{name}] vacío o no existe -> se omite")
        summary["status"] = "empty"
        return summary

    print(f"[{name}] imágenes encontradas: {len(paths)}")

    if len(paths) < 3:
        print(f"[{name}] menos de 3 imágenes; no se ejecuta K-means")
        summary["status"] = "too_few"
        return summary

    embeddings = compute_embeddings(paths, model, device)

    df_k = k_analysis(embeddings)
    best_k = pick_best_k(df_k)
    print(f"[{name}] K elegido (mejor silhouette): {best_k}")

    elbow_png = IMAGES_DIR / f"elbow_{name}.png"
    plot_elbow(df_k, best_k, elbow_png)

    k_xlsx = IMAGES_DIR / f"k_analysis_{name}.xlsx"
    df_k.to_excel(k_xlsx, index=False)

    km = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init=10)
    labels = km.fit_predict(embeddings)
    centers = km.cluster_centers_
    dists = np.linalg.norm(embeddings - centers[labels], axis=1)

    n = len(paths)
    target = min(TARGET_FRAMES_PER_DATASET, n)
    note_extra = ""
    if n < TARGET_FRAMES_PER_DATASET:
        note_extra = (f"dataset con {n} imágenes (< {TARGET_FRAMES_PER_DATASET}); "
                      f"se seleccionan todas")
        print(f"[{name}] {note_extra}")

    selected_order = diverse_selection(embeddings, target)
    selected_set = set(selected_order)
    order_map = {idx: rank + 1 for rank, idx in enumerate(selected_order)}

    # min_distance_to_selected respecto al conjunto final
    sel_emb = embeddings[selected_order]
    # matriz n x len(selected): tomar mín por fila
    diff = embeddings[:, None, :] - sel_emb[None, :, :]
    min_dist_to_sel = np.linalg.norm(diff, axis=2).min(axis=1)

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    pca_xy = pca.fit_transform(embeddings)

    pca_png = IMAGES_DIR / f"pca_kmeans_{name}.png"
    frame_names = [p.name for p in paths]
    plot_pca(pca_xy, labels, selected_order, frame_names, best_k, pca_png)

    selected_dir = IMAGES_DIR / f"selected_{name}"
    if selected_dir.exists():
        for old in selected_dir.iterdir():
            if old.is_file():
                old.unlink()
    selected_dir.mkdir(parents=True, exist_ok=True)
    copied = []
    for i in selected_order:
        dst = selected_dir / paths[i].name
        shutil.copy2(paths[i], dst)
        copied.append(paths[i].name)

    rows = []
    for i, p in enumerate(paths):
        sel = i in selected_set
        stype = "diverse_selected" if sel else "not_selected"
        rows.append({
            "dataset": name,
            "frame_name": p.name,
            "frame_path": str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "cluster": int(labels[i]),
            "selected": sel,
            "selection_type": stype,
            "selection_order": order_map.get(i, np.nan),
            "distance_to_centroid": float(dists[i]),
            "min_distance_to_selected": float(min_dist_to_sel[i]),
            "pca_x": float(pca_xy[i, 0]),
            "pca_y": float(pca_xy[i, 1]),
            "selected_k": best_k,
            "notes": note_extra if sel else "",
        })
    df_out = pd.DataFrame(rows)
    out_xlsx = IMAGES_DIR / f"pca_kmeans_{name}.xlsx"
    df_out.to_excel(out_xlsx, index=False)

    print(f"[{name}] frames seleccionados (diversos): {len(selected_order)}")
    print(f"[{name}] salidas: {selected_dir.name}/, {out_xlsx.name}, "
          f"{pca_png.name}, {elbow_png.name}, {k_xlsx.name}")

    summary["selected"] = sorted(copied)
    summary["outputs"] = [
        str(selected_dir.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        str(out_xlsx.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        str(pca_png.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        str(elbow_png.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        str(k_xlsx.relative_to(PROJECT_ROOT)).replace("\\", "/"),
    ]
    summary["best_k"] = best_k
    return summary


def main() -> int:
    if not IMAGES_DIR.is_dir():
        print(f"ERROR: no existe {IMAGES_DIR}")
        return 1

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")
    model = build_feature_extractor(device)

    summaries = []
    for name in DATASETS:
        try:
            summaries.append(process_dataset(name, model, device))
        except Exception as e:
            print(f"[{name}] ERROR: {e}")
            summaries.append({"dataset": name, "status": "error", "selected": [], "outputs": []})

    print("\n===== RESUMEN =====")
    for s in summaries:
        if s.get("status") != "ok":
            print(f"- {s['dataset']}: {s.get('status')}")
            continue
        print(f"- {s['dataset']} (k={s.get('best_k')}): {len(s['selected'])} frames")
        for fn in s["selected"]:
            print(f"    · {fn}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
