# xai_unified

Unified workspace for DRISE and Grad-CAM++ with shared inputs and results routing.

## Structure

- `data/images/` shared input images and labels
- `results/drise/` DRISE outputs
- `results/gradcampp/` Grad-CAM++ outputs
- `src/drise/` DRISE code
- `src/gradcampp/` Grad-CAM++ code
- `run.py` unified entrypoint

## Usage

Run DRISE:

```
python run.py --method drise
```

Run Grad-CAM++:

```
python run.py --method gradcampp --weights data/images/use_case/models/best.pt --input data/images/use_case/00901.jpg
```
