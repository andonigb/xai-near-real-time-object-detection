# Guía de ejecución en Google Colab

Este documento explica cómo ejecutar el proyecto **xai_unified** en Google Colab.
Para una demo interactiva paso a paso, abre directamente [`colab_demo.ipynb`](colab_demo.ipynb).

---

## Requisitos previos

- **GPU activada** en Colab: `Entorno de ejecución → Cambiar tipo de entorno → T4 GPU`
- El fichero de pesos del modelo (ver sección [Pesos del modelo](#pesos-del-modelo))
- Python 3.10+ (ya incluido en Colab)

---

## Instalación de dependencias

### 1. PyTorch (instalación separada obligatoria)

```bash
pip install torch==2.2.0 torchvision==0.17.0 \
    --index-url https://download.pytorch.org/whl/cu121
```

> Por qué versión fijada: `ultralytics==8.0.196` usa APIs internas
> (`attempt_load_weights`, `non_max_suppression`, `xywh2xyxy`) que cambiaron
> en versiones posteriores. Usar otra versión rompe Grad-CAM++.

### 2. Resto de dependencias

```bash
pip install -r requirements_colab.txt
```

---

## Obtener el proyecto

**Opción A — GitHub (repo público):**
```bash
git clone https://github.com/TU_USUARIO/TFG-INFOR.git /content/TFG-INFOR
```

**Opción B — Google Drive:**
```python
from google.colab import drive
drive.mount('/content/drive')

import shutil
shutil.copytree('/content/drive/MyDrive/TFG-INFOR', '/content/TFG-INFOR')
```

---

## Pesos del modelo

Los ficheros `.pt` **no están incluidos en el repositorio** (están en `.gitignore`).

### Opción A — Pesos personalizados `best.pt`

```python
from google.colab import drive
drive.mount('/content/drive')

import shutil
from pathlib import Path

dest = Path('/content/TFG-INFOR/xai_unified/data/images/use_case/models')
dest.mkdir(parents=True, exist_ok=True)
shutil.copy('/content/drive/MyDrive/best.pt', dest / 'best.pt')
```

### Opción B — Pesos estándar YOLOv8 (demo rápida, clases COCO)

```python
from ultralytics import YOLO
import shutil
from pathlib import Path

dest = Path('/content/TFG-INFOR/xai_unified/data/images/use_case/models')
dest.mkdir(parents=True, exist_ok=True)

YOLO('yolov8n.pt')  # se descarga automáticamente (~6 MB)
shutil.copy('yolov8n.pt', dest / 'best.pt')
```

> Con `yolov8n.pt` el modelo detecta clases COCO (persona, coche, etc.).
> Los resultados no serán equivalentes al modelo entrenado para el TFG,
> pero sirven para validar que el pipeline funciona.

---

## Ejecución

El script principal es `run.py`. Acepta rutas absolutas, por lo que no depende
del directorio de trabajo actual.

### Grad-CAM++

```bash
python /content/TFG-INFOR/xai_unified/run.py \
    --method gradcampp \
    --weights /content/TFG-INFOR/xai_unified/data/images/use_case/models/best.pt \
    --input   /content/TFG-INFOR/xai_unified/data/images/use_case/00901.jpg \
    --device  cuda:0 \
    --cam-method EigenGradCAM \
    --cam-layers 12,17,21 \
    --cam-conf-threshold 0.2
```

Tarda ~5-15 segundos con GPU T4.

### D-RISE (demo rápida, N=500)

```bash
python /content/TFG-INFOR/xai_unified/run.py \
    --method drise \
    --input   /content/TFG-INFOR/xai_unified/data/images/use_case/00901.jpg \
    --weights /content/TFG-INFOR/xai_unified/data/images/use_case/models/best.pt \
    --device       cuda:0 \
    --model-device cuda:0 \
    --N        500 \
    --gpu-batch 50 \
    --height   480 \
    --width    640 \
    --conf-thre 0.3 \
    --mask-type rise
```

Tarda ~3-5 minutos con GPU T4 y N=500.

### D-RISE (calidad alta, N=5000)

```bash
python /content/TFG-INFOR/xai_unified/run.py \
    --method drise \
    --input   /content/TFG-INFOR/xai_unified/data/images/use_case/00901.jpg \
    --weights /content/TFG-INFOR/xai_unified/data/images/use_case/models/best.pt \
    --device       cuda:0 \
    --model-device cuda:0 \
    --N        5000 \
    --gpu-batch 100 \
    --height   480 \
    --width    640 \
    --conf-thre 0.3 \
    --mask-type rise
```

> Con N=5000 y GPU T4 tarda ~30-60 minutos. Las máscaras se guardan en
> `results/drise/cache/masks/` y pueden reutilizarse con `--load-masks`.

---

## Resultados

Los resultados se guardan automáticamente en:

```
xai_unified/results/
  gradcampp/
    heatmaps/          ← mapas de activación (PNG)
    bounding_boxes/    ← imagen con detecciones (PNG)
    combined/          ← heatmap + detecciones superpuestos (PNG)
    metrics/           ← configuración y métricas en JSON
  drise/
    heatmaps/          ← mapas de saliencia (PNG)
    bounding_boxes/    ← imagen con detecciones (PNG)
    combined/          ← saliencia + detecciones superpuestos (PNG)
    metrics/           ← métricas por imagen en JSON
    cache/masks/       ← máscaras precomputadas (.npy)
```

Para descargar desde Colab: panel lateral **Files** → clic derecho en la carpeta → **Download**.

---

## Selección de frames diversos (PCA + K-means)

Script independiente del pipeline CAM/D-RISE para seleccionar 30 frames
visualmente diversos por dataset usando embeddings ResNet50 + farthest-first
traversal. No requiere pesos `.pt` ni interacción manual.

```bash
# Clonar repositorio
git clone https://github.com/TU_USUARIO/TFG-INFOR.git /content/TFG-INFOR
cd /content/TFG-INFOR/xai_unified

# Instalar dependencias necesarias
pip install torch torchvision scikit-learn pandas openpyxl matplotlib pillow

# Ejecutar selección de frames representativos/diversos
python scripts/select_representative_frames.py
```

Entradas esperadas: `data/images/dataset_1/`, `data/images/dataset_2/`.
Salidas en `data/images/`: `selected_dataset_*/`, `pca_kmeans_*.xlsx`,
`pca_kmeans_*.png`, `elbow_*.png`, `k_analysis_*.xlsx`. Usa GPU si está
disponible; si no, CPU automáticamente.

---

## Notas y limitaciones conocidas

| Aspecto | Detalle |
|---|---|
| Pesos `.pt` | No versionados. Deben subirse manualmente a Drive o descargarse de otro modo. |
| D-RISE con N=5000 | Requiere ~9 GB de RAM para las máscaras. Colab Pro recomendado para N alto. |
| GPU requerida | D-RISE en CPU es funcional pero extremadamente lento (horas con N=5000). |
| `--device cpu` | Funciona en ambos métodos para pruebas rápidas con N pequeño. |
| Imagen de ejemplo | `00901.jpg` incluida. Para otras imágenes, pasar la ruta con `--input`. |
| Modelos disponibles | `yolov8n/s/m/l/x.pt` también funcionan si se colocan en `models/`. |
