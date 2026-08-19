"""ComfyUI nodes for CropFormer entity segmentation (comfyui_cropformer_zngb).

Two nodes are provided:

* ``LoadCropFormerModel`` – loads a CropFormer checkpoint + config into a
  reusable ``CROPFORMER_MODEL`` object.
* ``CropFormerZNGB`` – runs promptless / class-agnostic entity segmentation on
  an image and outputs per-entity ``MASK``s together with per-entity RGBA
  cut-out ``IMAGE``s.
"""

from __future__ import annotations

import os
import logging

import cv2
import numpy as np
import torch

import folder_paths
import comfy.model_management as model_management

from .cropformer_engine import CropFormerModel, list_config_files, find_cropformer_root

logger = logging.getLogger("comfyui_cropformer_zngb")

# ---------------------------------------------------------------------------
# Model folder registration:  models/cropformer/*.pth
# ---------------------------------------------------------------------------
CROPFORMER_FOLDER = "cropformer"
_models_dir = os.path.join(folder_paths.models_dir, CROPFORMER_FOLDER)
os.makedirs(_models_dir, exist_ok=True)
try:
    folder_paths.add_model_folder_path(
        CROPFORMER_FOLDER, _models_dir, is_default=True
    )
except TypeError:  # older ComfyUI without is_default kwarg
    folder_paths.add_model_folder_path(CROPFORMER_FOLDER, _models_dir)


def _list_weights() -> list[str]:
    files: list[str] = []
    for ext in (".pth", ".pt", ".bin"):
        for f in folder_paths.get_filename_list(CROPFORMER_FOLDER):
            if f.lower().endswith(ext) and f not in files:
                files.append(f)
    return files


def _list_config_names() -> list[str]:
    """Return config choices as display names; mapped back to full paths later."""
    names = [os.path.relpath(p, _config_root()) if _config_root() else os.path.basename(p)
             for p in list_config_files()]
    return names or ["<run install.py first>"]


def _config_root() -> str | None:
    root = find_cropformer_root()
    return os.path.join(root, "configs") if root else None


def _resolve_config(name: str) -> str:
    """Map a config display name back to an absolute path."""
    root = _config_root()
    if root:
        candidate = os.path.join(root, name)
        if os.path.isfile(candidate):
            return candidate
    # fall back to matching basename among discovered configs
    for p in list_config_files():
        if os.path.basename(p) == os.path.basename(name):
            return p
    raise FileNotFoundError(
        f"Config '{name}' not found. Run install.py or place the CropFormer "
        "source under third_party/."
    )


# ---------------------------------------------------------------------------
# Node: LoadCropFormerModel
# ---------------------------------------------------------------------------
class LoadCropFormerModel:
    """Load a CropFormer entity-segmentation model."""

    @classmethod
    def INPUT_TYPES(cls):
        weights = _list_weights() or ["<put .pth in models/cropformer>"]
        return {
            "required": {
                "cropformer_model": (weights,),
                "config_name": (_list_config_names(),),
                "device": (["cuda", "cpu"],),
                "min_size": ("INT", {"default": 512, "min": 384, "max": 1600, "step": 32}),
                "max_size": ("INT", {"default": 1024, "min": 512, "max": 4096, "step": 32}),
                "crop_count": ("INT", {"default": 1, "min": 1, "max": 4, "step": 1}),
                "inference_precision": (["fp16", "fp32"],),
            }
        }

    RETURN_TYPES = ("CROPFORMER_MODEL",)
    RETURN_NAMES = ("cropformer_model",)
    FUNCTION = "load"
    CATEGORY = "ZNGB/CropFormer"

    # Keep a single GPU model. Caching every parameter combination leaks roughly
    # one checkpoint-sized allocation whenever a user changes a load setting.
    _cache: dict[tuple, CropFormerModel] = {}

    def load(self, cropformer_model: str, config_name: str, device: str,
             min_size: int, max_size: int, crop_count: int,
             inference_precision: str):
        weights_path = folder_paths.get_full_path(CROPFORMER_FOLDER, cropformer_model)
        if weights_path is None or not os.path.isfile(weights_path):
            raise FileNotFoundError(
                f"Weights '{cropformer_model}' not found under models/{CROPFORMER_FOLDER}/. "
                "Download a CropFormer checkpoint (e.g. CropFormer_hornet_3x_03823a.pth) "
                "from https://huggingface.co/datasets/qqlu1992/Adobe_EntitySeg"
            )
        config_path = _resolve_config(config_name)

        key = (config_path, weights_path, device, min_size, max_size,
               crop_count, inference_precision)
        model = self._cache.get(key)
        if model is None:
            self._cache.clear()
            model_management.unload_all_models()
            model_management.soft_empty_cache()
            model = CropFormerModel.load(
                config_path, weights_path, device, min_size, max_size,
                crop_count, inference_precision,
            )
            self._cache[key] = model
        return (model,)


# ---------------------------------------------------------------------------
# Node: CropFormerZNGB
# ---------------------------------------------------------------------------
class CropFormerZNGB:
    """Promptless, class-agnostic entity segmentation.

    Outputs one MASK and one RGBA IMAGE per detected entity.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "cropformer_model": ("CROPFORMER_MODEL",),
                "confidence_threshold": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01}),
                "mask_threshold": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01}),
                "min_area_ratio": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.0001}),
                "max_masks": ("INT", {"default": 100, "min": 1, "max": 1000, "step": 1}),
                "sort_by": (["score", "area_desc", "area_asc"],),
            }
        }

    RETURN_TYPES = ("MASK", "IMAGE", "BOUNDING_BOX")
    RETURN_NAMES = ("masks", "images", "bboxes")
    FUNCTION = "segment"
    CATEGORY = "ZNGB/CropFormer"

    def segment(self, image, cropformer_model, confidence_threshold, mask_threshold,
                min_area_ratio, max_masks, sort_by):
        if cropformer_model is None:
            raise ValueError("cropformer_model is required (connect Load CropFormer Model).")

        # image: [B, H, W, 3] float RGB in 0..1
        batch = image.detach().cpu().numpy()
        all_masks: list[np.ndarray] = []
        all_rgba: list[np.ndarray] = []
        all_bboxes: list[dict] = []
        threshold = float(mask_threshold)

        for b in range(batch.shape[0]):
            rgb = np.clip(batch[b] * 255.0, 0, 255).astype(np.uint8)  # HWC RGB
            bgr = rgb[:, :, ::-1].copy()  # detectron2 expects BGR
            H, W = rgb.shape[:2]

            masks, scores = cropformer_model.predict(bgr)  # [N,H,W] bool, [N]

            # filter by confidence
            keep = scores >= float(confidence_threshold)
            masks = masks[keep]
            scores = scores[keep]

            # filter by min area
            if min_area_ratio > 0 and masks.shape[0] > 0:
                areas = masks.reshape(masks.shape[0], -1).sum(axis=1)
                area_keep = areas >= (min_area_ratio * H * W)
                masks = masks[area_keep]
                scores = scores[area_keep]

            # ordering
            if masks.shape[0] > 0:
                if sort_by == "score":
                    order = np.argsort(-scores)
                else:
                    areas = masks.reshape(masks.shape[0], -1).sum(axis=1)
                    order = np.argsort(areas if sort_by == "area_asc" else -areas)
                masks = masks[order][: int(max_masks)]

            rgb_f = rgb.astype(np.float32) / 255.0
            for m in masks:
                alpha = m.astype(np.float32)  # binary 0/1
                all_masks.append(alpha)
                rgba = np.concatenate([rgb_f, alpha[..., None]], axis=-1)  # HWC4
                all_rgba.append(rgba)
                all_bboxes.append(_mask_to_bbox(alpha, threshold))

        if not all_masks:
            # return an empty (1,H,W) black mask / transparent image to stay valid
            H, W = batch.shape[1], batch.shape[2]
            empty_mask = torch.zeros((1, H, W), dtype=torch.float32)
            empty_img = torch.zeros((1, H, W, 4), dtype=torch.float32)
            logger.warning("CropFormer: no entities passed the filters.")
            return (empty_mask, empty_img, [])

        masks_t = torch.from_numpy(np.stack(all_masks, axis=0)).float()  # [N,H,W]
        images_t = torch.from_numpy(np.stack(all_rgba, axis=0)).float()  # [N,H,W,4]
        return (masks_t, images_t, all_bboxes)


def _mask_to_bbox(mask: np.ndarray, threshold: float) -> dict:
    """Return an official ComfyUI bounding box for a single mask."""
    ys, xs = np.where(mask >= float(threshold))
    if ys.size == 0:
        return {"x": 0, "y": 0, "width": 0, "height": 0}
    x1 = int(xs.min())
    y1 = int(ys.min())
    x2 = int(xs.max()) + 1
    y2 = int(ys.max()) + 1
    return {
        "x": x1,
        "y": y1,
        "width": x2 - x1,
        "height": y2 - y1,
    }


def _normalize_mask_image_batch(masks, images):
    if masks.ndim == 2:
        masks = masks.unsqueeze(0)
    if images.ndim == 3:
        images = images.unsqueeze(0)
    if masks.shape[0] != images.shape[0]:
        raise ValueError(
            "masks and images must have the same batch size: "
            f"got {masks.shape[0]} and {images.shape[0]}."
        )
    if masks.shape[1:3] != images.shape[1:3]:
        raise ValueError(
            "masks and images must have matching height and width: "
            f"got {tuple(masks.shape[1:3])} and {tuple(images.shape[1:3])}."
        )
    return masks, images


def _drop_indexes(masks, images, drop: set[int]):
    keep = [i for i in range(masks.shape[0]) if i not in drop]
    if not keep:
        logger.warning("CropFormer filter removed every candidate.")
        return (
            torch.zeros_like(images[:1]),
            torch.zeros_like(masks[:1]),
        )
    indexes = torch.tensor(keep, device=masks.device, dtype=torch.long)
    return (
        images.index_select(0, indexes.to(images.device)),
        masks.index_select(0, indexes),
    )


def _drop_index(masks, images, index: int):
    return _drop_indexes(masks, images, {index})


def _normalize_bboxes(bboxes, count: int):
    """Flatten CropFormer / official BOUNDING_BOX input to one box per mask."""
    if bboxes is None:
        return None
    if isinstance(bboxes, dict):
        boxes = [bboxes]
    elif isinstance(bboxes, list) and bboxes and isinstance(bboxes[0], list):
        boxes = [box for frame in bboxes for box in frame]
    elif isinstance(bboxes, (list, tuple)):
        boxes = list(bboxes)
    else:
        raise TypeError(
            "bboxes must be a dict, a list of dicts, or a per-frame list of dicts"
        )
    if len(boxes) != count:
        raise ValueError(
            "bboxes must have the same count as masks: "
            f"got {len(boxes)} and {count}."
        )
    return boxes


def _filter_bboxes(bboxes, drop: set[int], count: int):
    boxes = _normalize_bboxes(bboxes, count)
    if boxes is None:
        return []
    return [box for index, box in enumerate(boxes) if index not in drop]


def _estimate_checker_colors(rgb: np.ndarray, edge_width: int):
    height, width = rgb.shape[:2]
    margin = max(1, min(int(edge_width), height, width))
    edge_pixels = np.concatenate((
        rgb[:margin].reshape(-1, 3),
        rgb[-margin:].reshape(-1, 3),
        rgb[:, :margin].reshape(-1, 3),
        rgb[:, -margin:].reshape(-1, 3),
    ))
    chroma = edge_pixels.max(axis=1) - edge_pixels.min(axis=1)
    luminance = edge_pixels.mean(axis=1)
    neutral_bright = edge_pixels[(chroma <= 0.12) & (luminance >= 0.65)]
    if neutral_bright.shape[0] < 32:
        return None

    data = neutral_bright.astype(np.float32)
    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        30,
        0.001,
    )
    _, _, centers = cv2.kmeans(
        data, 2, None, criteria, 5, cv2.KMEANS_PP_CENTERS
    )
    if float(np.linalg.norm(centers[0] - centers[1])) < 0.015:
        return None
    return centers


def _find_checkerboard_background(
    binary: torch.Tensor,
    rgb: np.ndarray,
    edge_sample_width: int,
    color_tolerance: float,
    min_checker_ratio: float,
    min_score_gap: float,
) -> int | None:
    if binary.shape[0] < 2 or rgb.shape[-1] < 3:
        return None
    centers = _estimate_checker_colors(rgb, edge_sample_width)
    if centers is None:
        return None

    distances = np.linalg.norm(
        rgb[:, :, None, :] - centers[None, None, :, :], axis=-1
    )
    checker_pixels = torch.from_numpy(
        distances.min(axis=-1) <= float(color_tolerance)
    )
    scores: list[tuple[float, int]] = []
    for index, mask in enumerate(binary):
        area = int(mask.sum())
        checker_ratio = float((mask & checker_pixels).sum()) / max(area, 1)
        scores.append((checker_ratio, index))

    scores.sort(reverse=True)
    best_score, background_index = scores[0]
    second_score = scores[1][0]
    if (best_score < float(min_checker_ratio)
            or best_score - second_score < float(min_score_gap)):
        return None
    return background_index


def _find_residual_background(
    binary: torch.Tensor,
    min_hull_coverage: float,
    min_contain_ratio: float,
) -> int | None:
    """Return the residual-layer index, or None if it is not unique.

    A residual / leftover layer is the one whose convex hull covers almost the
    whole canvas and whose hull contains most other entities' centroids. This
    does not require the layer to be largest, to touch several edges, or to
    form a strict complement of the other masks.
    """
    count, height, width = binary.shape
    if count < 2:
        return None

    canvas_area = float(height * width)
    centroids: list[tuple[float, float] | None] = []
    for mask in binary:
        ys, xs = torch.where(mask)
        if ys.numel() == 0:
            centroids.append(None)
        else:
            centroids.append((float(ys.float().mean()), float(xs.float().mean())))

    candidates: list[tuple[int, float, int]] = []
    for index, mask in enumerate(binary):
        ys, xs = torch.where(mask)
        if ys.numel() < 3:
            continue
        points = np.stack((xs.numpy(), ys.numpy()), axis=1).astype(np.float32)
        hull = cv2.convexHull(points)
        hull_area = float(cv2.contourArea(hull))
        hull_coverage = hull_area / canvas_area
        if hull_coverage < float(min_hull_coverage):
            continue

        hull_map = np.zeros((height, width), dtype=np.uint8)
        cv2.fillConvexPoly(hull_map, hull.astype(np.int32), 1)
        contained = 0
        others = 0
        for other_index, centroid in enumerate(centroids):
            if other_index == index or centroid is None:
                continue
            others += 1
            row = int(round(centroid[0]))
            col = int(round(centroid[1]))
            if 0 <= row < height and 0 <= col < width and hull_map[row, col] > 0:
                contained += 1
        if others == 0:
            continue
        if contained / others >= float(min_contain_ratio):
            candidates.append((contained, hull_coverage, index))

    if not candidates:
        return None
    candidates.sort(reverse=True)
    best_contained, best_coverage, best_index = candidates[0]
    if len(candidates) > 1:
        second_contained, second_coverage, _ = candidates[1]
        if (
            second_contained == best_contained
            and abs(best_coverage - second_coverage) < 0.02
        ):
            return None
    return best_index


class CropFormerEdgeFilterZNGB:
    """Remove large background-like masks that occupy several canvas edges."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "masks": ("MASK",),
                "images": ("IMAGE",),
                "mask_threshold": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01}),
                "edge_margin": ("INT", {"default": 8, "min": 1, "max": 128, "step": 1}),
                "min_edge_coverage": ("FLOAT", {"default": 0.10, "min": 0.0, "max": 1.0, "step": 0.01}),
                "min_edge_sides": ("INT", {"default": 3, "min": 1, "max": 4, "step": 1}),
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("images", "masks")
    FUNCTION = "filter"
    CATEGORY = "ZNGB/CropFormer"

    def filter(self, masks, images, mask_threshold, edge_margin,
               min_edge_coverage, min_edge_sides):
        if masks.ndim == 2:
            masks = masks.unsqueeze(0)
        if images.ndim == 3:
            images = images.unsqueeze(0)
        if masks.shape[0] != images.shape[0]:
            raise ValueError(
                "masks and images must have the same batch size: "
                f"got {masks.shape[0]} and {images.shape[0]}."
            )
        if masks.shape[1:3] != images.shape[1:3]:
            raise ValueError(
                "masks and images must have matching height and width: "
                f"got {tuple(masks.shape[1:3])} and {tuple(images.shape[1:3])}."
            )

        binary = masks.detach().cpu() >= float(mask_threshold)
        height, width = binary.shape[1:3]
        margin = max(1, min(int(edge_margin), height, width))
        keep_indexes: list[int] = []

        for index, mask in enumerate(binary):
            edge_coverages = (
                float(mask[:margin, :].float().mean()),
                float(mask[-margin:, :].float().mean()),
                float(mask[:, :margin].float().mean()),
                float(mask[:, -margin:].float().mean()),
            )
            edge_sides = sum(
                coverage >= float(min_edge_coverage)
                for coverage in edge_coverages
            )
            is_background = edge_sides >= int(min_edge_sides)
            if not is_background:
                keep_indexes.append(index)

        if not keep_indexes:
            logger.warning("CropFormer edge filter removed every candidate.")
            return (
                torch.zeros_like(images[:1]),
                torch.zeros_like(masks[:1]),
            )

        indexes = torch.tensor(keep_indexes, device=masks.device, dtype=torch.long)
        filtered_masks = masks.index_select(0, indexes)
        filtered_images = images.index_select(0, indexes.to(images.device))
        return (filtered_images, filtered_masks)


class CropFormerResidualFilterZNGB:
    """Remove the leftover residual layer that wraps the other entities."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "masks": ("MASK",),
                "images": ("IMAGE",),
                "mask_threshold": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01}),
                "min_hull_coverage": ("FLOAT", {"default": 0.85, "min": 0.0, "max": 1.0, "step": 0.01}),
                "min_contain_ratio": ("FLOAT", {"default": 0.80, "min": 0.0, "max": 1.0, "step": 0.01}),
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("images", "masks")
    FUNCTION = "filter"
    CATEGORY = "ZNGB/CropFormer"

    def filter(self, masks, images, mask_threshold, min_hull_coverage,
               min_contain_ratio):
        if masks.ndim == 2:
            masks = masks.unsqueeze(0)
        if images.ndim == 3:
            images = images.unsqueeze(0)
        if masks.shape[0] != images.shape[0]:
            raise ValueError(
                "masks and images must have the same batch size: "
                f"got {masks.shape[0]} and {images.shape[0]}."
            )
        if masks.shape[1:3] != images.shape[1:3]:
            raise ValueError(
                "masks and images must have matching height and width: "
                f"got {tuple(masks.shape[1:3])} and {tuple(images.shape[1:3])}."
            )

        binary = masks.detach().cpu() >= float(mask_threshold)
        background_index = _find_residual_background(
            binary, min_hull_coverage, min_contain_ratio
        )
        if background_index is None:
            logger.info("CropFormer residual filter found no leftover layer.")
            return (images, masks)
        return _drop_index(masks, images, background_index)


class CropFormerHybridFilterZNGB:
    """Combine residual-layer and checkerboard background filters."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "masks": ("MASK",),
                "images": ("IMAGE",),
                "combine_mode": (["union", "intersection"],),
                "mask_threshold": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01}),
                "min_hull_coverage": ("FLOAT", {"default": 0.85, "min": 0.0, "max": 1.0, "step": 0.01}),
                "min_contain_ratio": ("FLOAT", {"default": 0.80, "min": 0.0, "max": 1.0, "step": 0.01}),
                "edge_sample_width": ("INT", {"default": 32, "min": 1, "max": 256, "step": 1}),
                "color_tolerance": ("FLOAT", {"default": 0.10, "min": 0.01, "max": 0.50, "step": 0.01}),
                "min_checker_ratio": ("FLOAT", {"default": 0.50, "min": 0.0, "max": 1.0, "step": 0.01}),
                "min_score_gap": ("FLOAT", {"default": 0.10, "min": 0.0, "max": 1.0, "step": 0.01}),
            },
            "optional": {
                "bboxes": ("BOUNDING_BOX",),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK", "BOUNDING_BOX")
    RETURN_NAMES = ("images", "masks", "bboxes")
    FUNCTION = "filter"
    CATEGORY = "ZNGB/CropFormer"

    def filter(self, masks, images, combine_mode, mask_threshold,
               min_hull_coverage, min_contain_ratio, edge_sample_width,
               color_tolerance, min_checker_ratio, min_score_gap, bboxes=None):
        masks, images = _normalize_mask_image_batch(masks, images)
        count = int(masks.shape[0])
        if count < 2:
            return (images, masks, _filter_bboxes(bboxes, set(), count))

        binary = masks.detach().cpu() >= float(mask_threshold)
        residual_index = _find_residual_background(
            binary, min_hull_coverage, min_contain_ratio
        )
        rgb = images[0, :, :, :3].detach().cpu().float().numpy()
        checker_index = _find_checkerboard_background(
            binary, rgb, edge_sample_width, color_tolerance,
            min_checker_ratio, min_score_gap,
        )

        residual_hits = set() if residual_index is None else {residual_index}
        checker_hits = set() if checker_index is None else {checker_index}
        if combine_mode == "intersection":
            drop = residual_hits & checker_hits
        else:
            drop = residual_hits | checker_hits

        if not drop:
            logger.info("CropFormer hybrid filter found no background candidate.")
            return (images, masks, _filter_bboxes(bboxes, set(), count))
        filtered_images, filtered_masks = _drop_indexes(masks, images, drop)
        return (filtered_images, filtered_masks, _filter_bboxes(bboxes, drop, count))


NODE_CLASS_MAPPINGS = {
    "LoadCropFormerModel_ZNGB": LoadCropFormerModel,
    "CropFormerZNGB": CropFormerZNGB,
    "CropFormerEdgeFilterZNGB": CropFormerEdgeFilterZNGB,
    "CropFormerResidualFilterZNGB": CropFormerResidualFilterZNGB,
    "CropFormerHybridFilterZNGB": CropFormerHybridFilterZNGB,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LoadCropFormerModel_ZNGB": "Load CropFormer Model",
    "CropFormerZNGB": "CropFormer ZNGB",
    "CropFormerEdgeFilterZNGB": "CropFormer Edge Filter ZNGB",
    "CropFormerResidualFilterZNGB": "CropFormer Residual Filter ZNGB",
    "CropFormerHybridFilterZNGB": "CropFormer Hybrid Filter ZNGB",
}