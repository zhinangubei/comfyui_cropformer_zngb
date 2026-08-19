"""comfyui_cropformer_zngb – CropFormer (High-Quality Entity Segmentation) nodes.

Promptless, class-agnostic entity segmentation for ComfyUI, based on
CropFormer (ICCV 2023, qqlu/Entity -> Entityv2/CropFormer).
"""

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
