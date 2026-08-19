"""CropFormer (High-Quality Entity Segmentation, ICCV 2023) inference engine.

This module wraps the official CropFormer inference pipeline (detectron2 +
mask2former project) so it can be driven from ComfyUI nodes.

The heavy dependencies (detectron2, the ``mask2former`` project and its custom
MSDeformAttn CUDA op) are imported lazily so that the node package can still be
imported by ComfyUI even before the dependencies have been installed. If they
are missing, a clear error is raised only when a model is actually loaded.

Reference inference flow (from ``demo_cropformer/demo_from_dirs.py``)::

    cfg = get_cfg()
    add_deeplab_config(cfg)
    add_maskformer2_config(cfg)
    cfg.merge_from_file(config_file)
    cfg.merge_from_list(["MODEL.WEIGHTS", weights])
    demo = VisualizationDemo(cfg)
    predictions = demo.run_on_image(bgr_image)
    masks  = predictions["instances"].pred_masks   # [N, H, W] bool
    scores = predictions["instances"].scores        # [N]
"""

from __future__ import annotations

import os
import sys
import glob
import logging

import numpy as np

logger = logging.getLogger("comfyui_cropformer_zngb")

HERE = os.path.dirname(os.path.abspath(__file__))

# Candidate locations for the CropFormer source tree. The "root" is the folder
# that directly contains the ``mask2former`` package and the ``demo_cropformer``
# folder (i.e. ``.../Entityv2/CropFormer``).
_SOURCE_SUBPATH = os.path.join("Entityv2", "CropFormer")


def find_cropformer_root() -> str | None:
    """Locate the CropFormer source root (folder containing ``mask2former``).

    Search order:
      1. ``CROPFORMER_PATH`` environment variable.
      2. ``<package>/third_party/Entity/Entityv2/CropFormer``.
      3. ``<package>/third_party/CropFormer``.
      4. Any ``*/Entityv2/CropFormer`` under ``<package>/third_party``.
    """
    candidates: list[str] = []

    env = os.environ.get("CROPFORMER_PATH")
    if env:
        candidates.append(env)
        candidates.append(os.path.join(env, _SOURCE_SUBPATH))

    third_party = os.path.join(HERE, "third_party")
    candidates.append(os.path.join(third_party, "Entity", _SOURCE_SUBPATH))
    candidates.append(os.path.join(third_party, "CropFormer"))
    candidates.extend(glob.glob(os.path.join(third_party, "*", _SOURCE_SUBPATH)))
    candidates.extend(glob.glob(os.path.join(third_party, "*", "CropFormer")))

    for c in candidates:
        if c and os.path.isdir(os.path.join(c, "mask2former")):
            return os.path.abspath(c)
    return None


def _ensure_source_on_path() -> str:
    """Add the CropFormer source (and its ``demo_cropformer`` dir) to ``sys.path``.

    Returns the resolved CropFormer root. Raises ``RuntimeError`` with actionable
    guidance if the source cannot be found.
    """
    root = find_cropformer_root()
    if root is None:
        raise RuntimeError(
            "CropFormer source not found. Run the installer "
            "(`python install.py` inside comfyui_cropformer_zngb) or set the "
            "CROPFORMER_PATH environment variable to the folder that contains "
            "the `mask2former` package (…/Entityv2/CropFormer)."
        )

    demo_dir = os.path.join(root, "demo_cropformer")
    for p in (root, demo_dir):
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)
    return root


def list_config_files() -> list[str]:
    """Return available entity-segmentation config yaml files (absolute paths).

    Only the top-level (non ``Base-*``) entity segmentation configs are returned
    so the dropdown stays meaningful.
    """
    root = find_cropformer_root()
    if root is None:
        return []
    cfg_root = os.path.join(root, "configs")
    results: list[str] = []
    for pattern in (
        os.path.join(cfg_root, "entityv2", "entity_segmentation", "*.yaml"),
        os.path.join(cfg_root, "entityv2", "**", "*.yaml"),
    ):
        for f in glob.glob(pattern, recursive=True):
            name = os.path.basename(f)
            if name.lower().startswith("base"):
                continue
            if f not in results:
                results.append(f)
    return sorted(results)


class CropFormerModel:
    """Holds a loaded CropFormer predictor and runs entity segmentation."""

    def __init__(self, demo, cfg, config_file: str, weights: str, device: str,
                 inference_precision: str):
        self.demo = demo
        self.cfg = cfg
        self.config_file = config_file
        self.weights = weights
        self.device = device
        self.inference_precision = inference_precision

    # -- construction --------------------------------------------------------
    @classmethod
    def load(cls, config_file: str, weights: str, device: str = "cuda",
             min_size: int = 512, max_size: int = 1024, crop_count: int = 1,
             inference_precision: str = "fp16") -> "CropFormerModel":
        """Build the detectron2 cfg + CropFormer predictor.

        Parameters
        ----------
        config_file: absolute path to a CropFormer entity-segmentation yaml.
        weights: absolute path to the ``.pth`` checkpoint.
        device: ``"cuda"`` / ``"cpu"`` (or ``"cuda:0"`` etc.).
        """
        _ensure_source_on_path()

        try:
            from detectron2.config import get_cfg
            from detectron2.projects.deeplab import add_deeplab_config
        except Exception as exc:  # pragma: no cover - env dependent
            raise RuntimeError(
                "detectron2 is not installed or failed to import. Run the "
                "installer (`python install.py`) inside comfyui_cropformer_zngb.\n"
                f"Original error: {exc}"
            ) from exc

        try:
            from mask2former import add_maskformer2_config
        except Exception as exc:  # pragma: no cover - env dependent
            raise RuntimeError(
                "The CropFormer `mask2former` project failed to import. This "
                "usually means the custom MSDeformAttn CUDA op is not built. "
                "Run the installer (`python install.py`).\n"
                f"Original error: {exc}"
            ) from exc

        # ``predictor`` lives inside demo_cropformer (added to sys.path above).
        from predictor import VisualizationDemo  # type: ignore

        if not os.path.isfile(config_file):
            raise FileNotFoundError(f"Config file not found: {config_file}")
        if not os.path.isfile(weights):
            raise FileNotFoundError(f"Weights file not found: {weights}")

        cfg = get_cfg()
        add_deeplab_config(cfg)
        add_maskformer2_config(cfg)
        cfg.merge_from_file(config_file)
        cfg.merge_from_list([
            "MODEL.WEIGHTS", weights,
            "MODEL.DEVICE", device,
            "INPUT.MIN_SIZE_TEST", int(min_size),
            "INPUT.MAX_SIZE_TEST", int(max_size),
            "ENTITY.CROP_SAMPLE_NUM_TEST", int(crop_count),
        ])
        cfg.freeze()

        demo = VisualizationDemo(cfg)
        logger.info(
            "CropFormer loaded: config=%s weights=%s device=%s size=%s/%s crops=%s precision=%s",
            os.path.basename(config_file), os.path.basename(weights), device,
            min_size, max_size, crop_count, inference_precision,
        )
        return cls(demo, cfg, config_file, weights, device, inference_precision)

    # -- inference -----------------------------------------------------------
    def predict(self, bgr_image: np.ndarray):
        """Run the model on a single BGR uint8 HxWxC image.

        Returns ``(masks, scores)`` where ``masks`` is a bool ``np.ndarray`` of
        shape ``[N, H, W]`` and ``scores`` is a float ``np.ndarray`` ``[N]``.
        """
        import torch

        use_amp = self.device.startswith("cuda") and self.inference_precision == "fp16"
        try:
            with torch.inference_mode(), torch.autocast(
                device_type="cuda", dtype=torch.float16, enabled=use_amp
            ):
                predictions = self.demo.run_on_image(bgr_image)
        except torch.OutOfMemoryError:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            raise RuntimeError(
                "CropFormer ran out of GPU memory. Reduce min_size/max_size or "
                "crop_count in Load CropFormer Model, use fp16, and unload other "
                "ComfyUI models before running it."
            ) from None
        instances = predictions["instances"].to("cpu")
        pred_masks = instances.pred_masks
        pred_scores = instances.scores

        if isinstance(pred_masks, torch.Tensor):
            masks = pred_masks.numpy()
        else:
            masks = np.asarray(pred_masks)
        if isinstance(pred_scores, torch.Tensor):
            scores = pred_scores.numpy()
        else:
            scores = np.asarray(pred_scores)
        return masks.astype(bool), scores.astype(np.float32)
