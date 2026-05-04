"""Evaluate XAI results (CAM + D-RISE) into a single metrics.csv.

Escanea una carpeta `results_dir` con pares .npy/.json ya generados
(por run.py --method gradcampp o por el script D-RISE del repo) y produce
un unico CSV:

    <results_dir>/csv/metrics.csv

No regenera heatmaps ni reinterpreta el score de forma global: cada fila es
una ejecucion cruda con 4 metricas de localizacion. No hay global_score, no
hay rankings, no hay medias/stds, no hay etiquetas de calidad.

Fuentes soportadas (auto-detectadas por campos del JSON)
--------------------------------------------------------
  - "cam"   : JSON con `config.cam_method` (formato gradcampp del repo).
              Pareo 1:1 por stem con el .npy.
  - "drise" : JSON con `mask_type` y `detections[]` en la raiz (formato
              drise_yolov8_alldetections.py). 1 JSON <-> N .npy (uno por
              detection explicada). Pareo por prefijo del stem JSON +
              `_class_{cid}_`.

Flujo esperado (NO mezcla)
--------------------------
El caso de uso recomendado son *dos directorios separados*:
  - CAM   -> results/seleccion_cam/    (o tu DRIVE_BASE/CAM en Colab)
  - DRISE -> results/drise/            (o tu DRIVE_BASE/DRISE en Colab)
Cada invocacion evalua UNA carpeta y produce UN CSV dentro. El script
soporta carpetas mixtas por robustez pero no es el flujo recomendado.

Sobre `execution_time_seconds`
------------------------------
Solo lo leen los JSON de CAM (`heatmap_stats.execution_time_seconds`). El
script D-RISE del repo no persiste el tiempo, asi que TODAS las filas
`source=drise` saldran con `execution_time_seconds=NaN` + la observacion
`"no execution_time_seconds in drise json"`. NaN aqui significa "no
medido", NO "rapido" ni "irrelevante". La comparacion temporal CAM vs
D-RISE no es posible con los datos actuales del repo.

Sobre el modo de mascara (--mask-mode)
--------------------------------------
CAM produce un heatmap por imagen: su mascara natural es la UNION de
todas las bbox relevantes (--classes) de la escena. D-RISE produce un
heatmap *por detection*: su mascara natural es solo la bbox de ESA
detection concreta. Forzar la misma mascara en ambos esconde la
diferencia de diseno.

  - auto (default)  : CAM -> union_of_relevant_bboxes ; DRISE -> target
  - union           : ambos con union de relevantes (comparacion directa,
                      sesgo conocido en DRISE)
  - target          : DRISE con solo su detection; en CAM no existe target
                      asi que cae de vuelta a union y se anota.

Con `auto`, las filas CAM y D-RISE NO son estrictamente comparables
metrica a metrica: cada fuente mide lo que le corresponde. La columna
`mask_mode` del CSV deja trazabilidad por fila.

Supuestos pendientes de validar con datos D-RISE reales
-------------------------------------------------------
- Se asume que `bbox_xyxy` y el saliency .npy estan en el mismo sistema
  de coordenadas (el input resize (args.height, args.width) del script
  D-RISE). Esto NO ha sido verificado con datos reales al escribir este
  script, solo leyendo drise_yolov8_alldetections.py:172-247. Antes de
  confiar en las metricas D-RISE, correr con un lote pequeno y validar
  visualmente que las bbox caen donde deberian sobre el heatmap. Hay un
  auto-check en runtime que anota `"WARN drise coord mismatch?"` en
  `observations` si bbox sale de la shape del heatmap.

Metricas calculadas (por fila)
------------------------------
  - activation_inside_bbox_ratio : suma_dentro / suma_total
  - inside_outside_mean_ratio    : media_dentro / media_fuera
  - top10_inside_bbox_ratio      : fraccion del top-k% de pixeles que cae
                                   dentro de la mascara
  - execution_time_seconds       : leido del JSON (solo CAM, NaN en DRISE)

CSV de salida: 16 columnas, ordenado por `frame` y luego `method`.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd


_ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS_DIR = _ROOT / "results" / "seleccion_cam"
DEFAULT_CLASSES = ("person", "dog", "car")
DEFAULT_TOPK_PCT = 10.0
DEFAULT_MASK_MODE = "auto"

COLUMNS = [
    "frame",
    "source",
    "method",
    "config",
    "model",
    "mask_mode",
    "activation_inside_bbox_ratio",
    "inside_outside_mean_ratio",
    "top10_inside_bbox_ratio",
    "deletion_score",
    "execution_time_seconds",
    "n_bboxes_used",
    "n_detections_total",
    "classes_detected",
    "observations",
    "npy_file",
    "json_file",
]

# Umbrales para robustez numerica de las metricas.
# EPS_SUM: suma total del heatmap por debajo de la cual la activacion se
#   considera nula y los ratios no se pueden calcular de forma fiable.
# EPS_MEAN_FLOOR: piso absoluto para el denominador de inside/outside.
# EPS_MEAN_REL : fraccion de la escala (max|mean_in|, |mean_out|) por debajo
#   de la cual el denominador se considera demasiado pequeno.
# MAX_RATIO: cap superior aceptable para inside_outside_mean_ratio. Por
#   encima de este valor el ratio es indistinguible de un fallo numerico.
EPS_SUM = 1e-12
EPS_MEAN_FLOOR = 1e-9
EPS_MEAN_REL = 1e-6
MAX_RATIO = 1e4

_METRIC_KEYS = (
    "activation_inside_bbox_ratio",
    "inside_outside_mean_ratio",
    "top10_inside_bbox_ratio",
)

# Regex para extraer el model_type del stem de una .npy D-RISE:
#   "img{name}_m_{model_type}_d_{mask_filename}_class_{cid}_bb_{norm_bbox}"
_DRISE_NPY_MODEL_RE = re.compile(r"_m_(.+?)_d_")


# ---------------------------------------------------------------------------
# Metricas nucleo (sin cambios respecto a la version CAM-only)
# ---------------------------------------------------------------------------

def _build_bbox_mask(bboxes, shape):
    """Mascara binaria (H, W) uniendo bboxes xyxy.

    Devuelve (mask, n_usadas, obs_list). obs_list contiene observaciones
    sobre clipping y bboxes invalidas (se anaden a la columna observations).
    """
    h, w = shape
    mask = np.zeros(shape, dtype=bool)
    n_used = 0
    n_invalid = 0
    any_clipped = False
    for x1, y1, x2, y2 in bboxes:
        # Detectar si la bbox original cae fuera de la imagen antes de clip.
        if x1 < 0 or y1 < 0 or x2 > w or y2 > h:
            any_clipped = True
        x1c = max(0, int(np.floor(x1)))
        y1c = max(0, int(np.floor(y1)))
        x2c = min(w, int(np.ceil(x2)))
        y2c = min(h, int(np.ceil(y2)))
        if x2c > x1c and y2c > y1c:
            mask[y1c:y2c, x1c:x2c] = True
            n_used += 1
        else:
            n_invalid += 1

    obs = []
    if any_clipped:
        obs.append("bbox_clipped_to_image")
    if n_invalid > 0:
        obs.append("invalid_bbox_skipped")
    return mask, n_used, obs


def _compute_metrics(heatmap, mask, topk_pct):
    """Calcula las 3 metricas de localizacion sobre el heatmap dado una mascara.

    Devuelve (dict_de_metricas, obs_list). Cuando una metrica no se puede
    calcular de forma fiable, se devuelve NaN y se anade una observacion
    en obs_list. Nunca se devuelven valores absurdamente grandes (Inf o
    ratios > MAX_RATIO se substituyen por NaN con observacion).
    """
    nan_metrics = {
        "activation_inside_bbox_ratio": float("nan"),
        "inside_outside_mean_ratio": float("nan"),
        "top10_inside_bbox_ratio": float("nan"),
    }

    if heatmap.size == 0:
        return nan_metrics, ["empty_heatmap"]

    hm = heatmap.astype(np.float64)

    if not np.isfinite(hm).all():
        return nan_metrics, ["heatmap_contains_nan_or_inf"]

    inside = hm[mask]
    outside = hm[~mask]

    obs: list[str] = []
    total_sum = float(hm.sum())
    if abs(total_sum) < EPS_SUM:
        return nan_metrics, ["near_zero_total_activation"]

    # 1) activation_inside_bbox_ratio
    inside_sum = float(inside.sum())
    raw_act = inside_sum / total_sum
    activation_inside_bbox_ratio = max(0.0, min(1.0, raw_act))
    if abs(raw_act - activation_inside_bbox_ratio) > 1e-6:
        obs.append("activation_ratio_clamped")

    # 2) inside_outside_mean_ratio
    if inside.size == 0:
        inside_outside_mean_ratio = float("nan")
        obs.append("no_inside_pixels")
    elif outside.size == 0:
        inside_outside_mean_ratio = float("nan")
        obs.append("no_outside_pixels")
    else:
        mean_inside = float(inside.mean())
        mean_outside = float(outside.mean())
        if not (np.isfinite(mean_inside) and np.isfinite(mean_outside)):
            inside_outside_mean_ratio = float("nan")
            obs.append("non_finite_means")
        elif mean_outside <= 0:
            inside_outside_mean_ratio = float("nan")
            obs.append("non_positive_outside_mean")
        else:
            scale = max(abs(mean_inside), abs(mean_outside))
            eps_mean = max(EPS_MEAN_FLOOR, EPS_MEAN_REL * scale)
            if abs(mean_outside) < eps_mean:
                inside_outside_mean_ratio = float("nan")
                obs.append("near_zero_outside_mean")
            else:
                ratio = mean_inside / mean_outside
                if not np.isfinite(ratio) or ratio > MAX_RATIO:
                    inside_outside_mean_ratio = float("nan")
                    obs.append("ratio_above_cap")
                else:
                    inside_outside_mean_ratio = ratio

    # 3) top10_inside_bbox_ratio
    n_pixels = hm.size
    if n_pixels < 10:
        top10_inside_bbox_ratio = float("nan")
        obs.append("heatmap_too_small_for_topk")
    else:
        flat = hm.flatten()
        # Heatmap uniforme: argpartition deviene arbitrario; usamos el
        # area cubierta por la mascara como proxy honesto.
        if float(flat.max() - flat.min()) <= EPS_SUM:
            inside_pixels = int(mask.sum())
            top10_inside_bbox_ratio = inside_pixels / float(n_pixels)
            top10_inside_bbox_ratio = max(0.0, min(1.0, top10_inside_bbox_ratio))
            obs.append("top10_uniform_heatmap_used_area_proxy")
        else:
            k = max(1, int(round(n_pixels * topk_pct / 100.0)))
            top_idx = np.argpartition(flat, -k)[-k:]
            top_flat = np.zeros_like(flat, dtype=bool)
            top_flat[top_idx] = True
            top_mask = top_flat.reshape(hm.shape)
            inside_top = int((top_mask & mask).sum())
            raw_top = inside_top / float(k)
            top10_inside_bbox_ratio = max(0.0, min(1.0, raw_top))

    return {
        "activation_inside_bbox_ratio": activation_inside_bbox_ratio,
        "inside_outside_mean_ratio": inside_outside_mean_ratio,
        "top10_inside_bbox_ratio": top10_inside_bbox_ratio,
    }, obs


# ---------------------------------------------------------------------------
# Deteccion de formato y acceso unificado
# ---------------------------------------------------------------------------

def _detect_kind(payload):
    """Devuelve 'cam', 'drise' o None segun los campos del JSON."""
    cfg = payload.get("config")
    if isinstance(cfg, dict) and "cam_method" in cfg:
        return "cam"
    if "mask_type" in payload and isinstance(payload.get("detections"), list):
        return "drise"
    return None


def _get_exec_time(payload, kind):
    """Devuelve execution_time_seconds si existe, o None.

    Aviso: en D-RISE SIEMPRE devuelve None porque el script del repo no
    persiste el tiempo. NaN en el CSV significa "no medido", NO "rapido".
    """
    if kind == "cam":
        return payload.get("heatmap_stats", {}).get("execution_time_seconds")
    return None


def _extract_model_from_drise_npy(path):
    if path is None:
        return ""
    match = _DRISE_NPY_MODEL_RE.search(path.stem)
    return match.group(1) if match else ""


def _find_drise_npy_candidates(json_stem, class_id, npy_items, npy_stem=None):
    """Busca .npy correspondiente a una deteccion D-RISE.

    Via primaria: matching exacto por ``npy_stem`` (campo guardado en el JSON
    desde la version con naming ``frame_*``).  Solo si ``npy_stem`` no esta
    disponible (JSONs antiguos) se recurre al fallback por prefijo + needle.
    """
    # Matching exacto si el JSON proporciona npy_stem
    if npy_stem:
        exact = [path for (stem, path) in npy_items if stem == npy_stem]
        if exact:
            return sorted(exact)

    # Fallback: prefix + needle (backward compat con JSONs sin npy_stem)
    prefix = f"{json_stem}_"
    needle = f"_class{class_id}_"
    out = [path for (stem, path) in npy_items if stem.startswith(prefix) and needle in stem]
    return sorted(out)


# ---------------------------------------------------------------------------
# Procesado CAM
# ---------------------------------------------------------------------------

def _process_cam_json(json_path, payload, npy_by_stem, classes, topk_pct, mask_mode_arg):
    npy_path = npy_by_stem.get(json_path.stem)
    if npy_path is None:
        print(f"[WARN] CAM sin .npy para {json_path.name}", file=sys.stderr)
        return []

    metrics_j = payload.get("metrics", {})
    config = payload.get("config", {})

    detections_all = metrics_j.get("detections", [])
    classes_det = "|".join(
        sorted({det.get("class_name", "") for det in detections_all if det.get("class_name")})
    )

    method = config.get("cam_method", "") or ""
    layers = config.get("cam_layers", []) or []
    config_tag = "-".join(str(value) for value in layers) if layers else ""
    model = Path(payload.get("weights", "")).stem
    frame = Path(metrics_j.get("image_path", "")).stem or json_path.stem

    # CAM no tiene "target detection" por heatmap, asi que mask_mode efectivo
    # siempre es union. Si el usuario pidio target, anotamos la degradacion.
    eff_mode = "union"
    obs = []
    if mask_mode_arg == "target":
        obs.append("mask_mode=target requested but CAM has no target detection; fallback=union")

    heatmap = np.load(npy_path)
    if heatmap.ndim != 2:
        print(f"[WARN] {npy_path.name}: heatmap ndim={heatmap.ndim}, esperado 2", file=sys.stderr)
        return []
    h, w = heatmap.shape

    # deletion_score si lo persistio el pipeline; si no, NaN + observacion.
    cam_deletion = metrics_j.get("deletion_score")
    if cam_deletion is None:
        cam_deletion = float("nan")
        obs.append("deletion_not_applicable")

    row = {
        "frame": frame,
        "source": "cam",
        "method": method,
        "config": config_tag,
        "model": model,
        "mask_mode": eff_mode,
        "activation_inside_bbox_ratio": float("nan"),
        "inside_outside_mean_ratio": float("nan"),
        "top10_inside_bbox_ratio": float("nan"),
        "deletion_score": cam_deletion,
        "execution_time_seconds": _get_exec_time(payload, "cam"),
        "n_bboxes_used": 0,
        "n_detections_total": len(detections_all),
        "classes_detected": classes_det,
        "observations": "",
        "npy_file": npy_path.name,
        "json_file": json_path.name,
    }

    img_h = metrics_j.get("image_height", h)
    img_w = metrics_j.get("image_width", w)
    if (img_h, img_w) != (h, w):
        obs.append(
            f"heatmap_image_shape_mismatch (image={img_h}x{img_w} heatmap={h}x{w})"
        )
        row["observations"] = "; ".join(obs)
        return [row]

    relevant = [det for det in detections_all if det.get("class_name") in classes]
    if not relevant:
        obs.append(f"no bboxes para classes={sorted(classes)}")
        row["observations"] = "; ".join(obs)
        return [row]

    bboxes = [det["bbox"] for det in relevant if det.get("bbox") is not None]
    mask, n_used, mask_obs = _build_bbox_mask(bboxes, (h, w))
    obs.extend(mask_obs)
    row["n_bboxes_used"] = n_used
    if n_used == 0:
        obs.append("todas las bbox se clipan a area 0")
        row["observations"] = "; ".join(obs)
        return [row]

    metrics_dict, metric_obs = _compute_metrics(heatmap, mask, topk_pct)
    row.update(metrics_dict)
    obs.extend(metric_obs)
    row["observations"] = "; ".join(obs)
    return [row]


# ---------------------------------------------------------------------------
# Procesado D-RISE
# ---------------------------------------------------------------------------

def _process_drise_json(json_path, payload, npy_items, classes, topk_pct, mask_mode_arg):
    rows = []
    detections_all = payload.get("detections", []) or []
    classes_det = "|".join(
        sorted({det.get("class_name", "") for det in detections_all if det.get("class_name")})
    )
    mask_filename = payload.get("mask_filename") or ""
    mask_type_raw = payload.get("mask_type") or ""
    method_str = f"D-RISE-{mask_type_raw}" if mask_type_raw else "D-RISE"
    config_tag = mask_filename
    frame = payload.get("image_name") or Path(payload.get("image_path", "")).stem or json_path.stem

    eff_mode = "target" if mask_mode_arg in ("auto", "target") else "union"

    for det in detections_all:
        try:
            cid = int(det.get("class_id"))
        except (TypeError, ValueError):
            print(f"[WARN] {json_path.name}: detection sin class_id valido", file=sys.stderr)
            continue
        cname = det.get("class_name", "")

        # En target, las detections cuya clase no es relevante no se puntuan.
        if eff_mode == "target" and cname not in classes:
            continue

        # HYPOTHESIS -- bbox_xyxy coord system:
        # drise_yolov8_alldetections.py alimenta el tensor y el explainer con
        # la imagen ya redimensionada a (args.height, args.width), y guarda
        # el bbox xyxy *desde ese mismo tensor* (box.xyxy). Por tanto el
        # saliency .npy y bbox_xyxy deberian estar en el mismo sistema de
        # coords. NO verificado con datos reales; auto-check mas abajo.
        bbox = det.get("bbox_xyxy") or det.get("bbox")

        npy_stem = det.get("npy_stem")
        candidates = _find_drise_npy_candidates(json_path.stem, cid, npy_items, npy_stem=npy_stem)

        obs = ["missing_execution_time"]
        if eff_mode == "target":
            obs.append("mask_mode=target_detection_only")

        # deletion_score si el JSON lo persistio (no es el caso por defecto).
        drise_deletion = det.get("deletion_score")
        if drise_deletion is None:
            drise_deletion = payload.get("deletion_score")
        if drise_deletion is None:
            drise_deletion = float("nan")
            obs.append("deletion_not_applicable")

        base = {
            "frame": frame,
            "source": "drise",
            "method": method_str,
            "config": config_tag,
            "model": "",
            "mask_mode": eff_mode,
            "activation_inside_bbox_ratio": float("nan"),
            "inside_outside_mean_ratio": float("nan"),
            "top10_inside_bbox_ratio": float("nan"),
            "deletion_score": drise_deletion,
            "execution_time_seconds": float("nan"),
            "n_bboxes_used": 0,
            "n_detections_total": len(detections_all),
            "classes_detected": classes_det,
            "observations": "",
            "npy_file": "",
            "json_file": json_path.name,
        }

        if len(candidates) == 0:
            obs.insert(0, f"no matching .npy for class={cid}")
            base["observations"] = "; ".join(obs)
            rows.append(base)
            continue

        if len(candidates) >= 2:
            cand_names = [candidate.name for candidate in candidates]
            msg = (
                f"AMBIGUOUS: {len(candidates)} .npy candidates for class={cid}; "
                f"row intentionally not scored to avoid silent mismatch. "
                f"Candidates: {cand_names}"
            )
            obs.insert(0, msg)
            print(f"[WARN] {json_path.name}: {msg}", file=sys.stderr)
            base["observations"] = "; ".join(obs)
            rows.append(base)
            continue

        npy_path = candidates[0]
        base["npy_file"] = npy_path.name
        base["model"] = _extract_model_from_drise_npy(npy_path)

        heatmap = np.load(npy_path)
        if heatmap.ndim != 2:
            obs.append(f"heatmap ndim={heatmap.ndim} (esperado 2); fila no puntuada")
            base["observations"] = "; ".join(obs)
            rows.append(base)
            continue
        h, w = heatmap.shape

        # Auto-check coord mismatch: si el bbox sale de la shape del heatmap,
        # bbox y heatmap estan en sistemas de coords distintos. En ese caso
        # las metricas localizadas no son fiables: NaN + observacion.
        if bbox is not None and len(bbox) == 4:
            x1, y1, x2, y2 = bbox
            if max(x2, y2) > max(h, w) * 1.01 or min(x1, y1) < -1.0:
                obs.append(
                    f"heatmap_image_shape_mismatch (npy_shape={h}x{w} bbox={[round(value, 2) for value in bbox]})"
                )
                base["observations"] = "; ".join(obs)
                rows.append(base)
                continue

        if eff_mode == "target":
            bboxes = [bbox] if bbox is not None else []
        else:
            relevant = [item for item in detections_all if item.get("class_name") in classes]
            bboxes = [item.get("bbox_xyxy") or item.get("bbox") for item in relevant]
            bboxes = [bbox_item for bbox_item in bboxes if bbox_item is not None and len(bbox_item) == 4]

        if not bboxes:
            obs.append(f"no bboxes para classes={sorted(classes)}")
            base["observations"] = "; ".join(obs)
            rows.append(base)
            continue

        mask, n_used, mask_obs = _build_bbox_mask(bboxes, (h, w))
        obs.extend(mask_obs)
        base["n_bboxes_used"] = n_used
        if n_used == 0:
            obs.append("todas las bbox se clipan a area 0")
            base["observations"] = "; ".join(obs)
            rows.append(base)
            continue

        metrics_dict, metric_obs = _compute_metrics(heatmap, mask, topk_pct)
        base.update(metrics_dict)
        obs.extend(metric_obs)
        base["observations"] = "; ".join(obs)
        rows.append(base)

    return rows


# ---------------------------------------------------------------------------
# Descubrimiento de ficheros
# ---------------------------------------------------------------------------

def _discover_json(results_dir):
    """Encuentra todos los .json bajo results_dir, saltando csv/ y legacy."""
    out = []
    for path in sorted(results_dir.rglob("*.json")):
        if "csv" in path.parts:
            continue
        if path.stem.startswith("metrics_"):
            continue
        out.append(path)
    return out


def _build_npy_index(results_dir):
    """Indexa .npy bajo results_dir. Devuelve (by_stem, items=[(stem, path)])."""
    by_stem = {}
    items = []
    for path in results_dir.rglob("*.npy"):
        if "csv" in path.parts:
            continue
        by_stem[path.stem] = path
        items.append((path.stem, path))
    return by_stem, items


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Carpeta con los pares .npy/.json ya generados",
    )
    parser.add_argument(
        "--classes",
        default=",".join(DEFAULT_CLASSES),
        help="Clases relevantes separadas por coma (default: person,dog,car)",
    )
    parser.add_argument(
        "--topk-percent",
        type=float,
        default=DEFAULT_TOPK_PCT,
        help="Porcentaje superior de activacion para top-k ratio (default: 10)",
    )
    parser.add_argument(
        "--mask-mode",
        choices=["auto", "union", "target"],
        default=DEFAULT_MASK_MODE,
        help=(
            "Como construir la mascara de evaluacion. "
            "auto: CAM=union, DRISE=target (default). "
            "union: union de bboxes de --classes en ambos. "
            "target: solo la bbox de la detection explicada (DRISE); "
            "en CAM cae de vuelta a union con aviso."
        ),
    )
    args = parser.parse_args()

    results_dir = args.results_dir.resolve()
    classes = {value.strip() for value in args.classes.split(",") if value.strip()}
    topk_pct = args.topk_percent
    mask_mode = args.mask_mode

    if not results_dir.exists():
        sys.exit(f"[ERROR] results-dir no existe: {results_dir}")

    json_files = _discover_json(results_dir)
    if not json_files:
        sys.exit(f"[ERROR] no hay .json en {results_dir}")

    npy_by_stem, npy_items = _build_npy_index(results_dir)

    print(f"Procesando {len(json_files)} JSON desde {results_dir}")
    print(f"Clases relevantes: {sorted(classes)}")
    print(f"Top-k percent    : {topk_pct}")
    print(f"Mask mode        : {mask_mode}")
    print(f"NPY indexados    : {len(npy_items)}")

    all_rows = []
    for json_path in json_files:
        try:
            with open(json_path, "r", encoding="utf-8") as file_handle:
                payload = json.load(file_handle)
        except Exception as exc:  # pragma: no cover - CLI robustness
            print(f"[ERROR] {json_path.name}: {exc}", file=sys.stderr)
            continue

        kind = _detect_kind(payload)
        if kind is None:
            print(f"[WARN] formato desconocido: {json_path.name}", file=sys.stderr)
            continue

        try:
            if kind == "cam":
                rows = _process_cam_json(
                    json_path, payload, npy_by_stem, classes, topk_pct, mask_mode
                )
            else:
                rows = _process_drise_json(
                    json_path, payload, npy_items, classes, topk_pct, mask_mode
                )
        except Exception as exc:  # pragma: no cover - CLI robustness
            print(f"[ERROR] {json_path.name}: {exc}", file=sys.stderr)
            continue

        all_rows.extend(rows)

    if not all_rows:
        sys.exit("[ERROR] no se generaron filas.")

    df = pd.DataFrame(all_rows, columns=COLUMNS)
    df = df.sort_values(by=["frame", "method"], kind="mergesort").reset_index(drop=True)

    csv_dir = results_dir / "csv"
    csv_dir.mkdir(parents=True, exist_ok=True)
    out_path = csv_dir / "metrics.csv"
    df.to_csv(out_path, index=False)
    print(f"\nCSV generado: {out_path}  ({len(df)} filas, {len(df.columns)} columnas)")

    drise_no_time = int(((df["source"] == "drise") & df["execution_time_seconds"].isna()).sum())
    if drise_no_time > 0:
        print(
            f"[info] D-RISE filas sin execution_time_seconds: {drise_no_time}. "
            f"La comparacion temporal con CAM queda incompleta."
        )


if __name__ == "__main__":
    main()
