# comfyui_cropformer_zngb

面向 ComfyUI 的 **CropFormer 实体分割** 节点包。基于 *High-Quality Entity
Segmentation*（ICCV 2023 Oral，[qqlu/Entity → Entityv2/CropFormer](https://github.com/qqlu/Entity)）。

CropFormer 是**类别无关 / 无提示词 / 无语义**的实体分割模型。

## 节点

### Load CropFormer Model
| 输入 | 说明 |
| --- | --- |
| `cropformer_model` | `models/cropformer/` 下的 `.pth` 权重 |
| `config_name` | CropFormer 实体分割配置（安装源码后自动列出） |
| `device` | `cuda` / `cpu` |

输出：`CROPFORMER_MODEL`

### CropFormer ZNGB
| 输入 | 说明 |
| --- | --- |
| `image` | 输入图像 `IMAGE` |
| `cropformer_model` | 上一节点输出 |
| `confidence_threshold` | 实体置信度阈值（默认 0.5） |
| `mask_threshold` | mask 二值化阈值（预留） |
| `min_area_ratio` | 过滤过小实体（占整图面积比） |
| `max_masks` | 最多输出多少个实体 |
| `sort_by` | `score` / `area_desc` / `area_asc` 排序 |

输出：
- `masks`：`MASK`，形状 `[N, H, W]`，每个实体一张
- `images`：`IMAGE`，形状 `[N, H, W, 4]`，每个实体一张**带 alpha 的 RGBA** 抠图
- `bboxes`：`BOUNDING_BOX`，与 `masks` 一一对应的 `{x, y, width, height}` 列表，可直接接 SAM3 / `crop img by bboxes`

### CropFormer Residual Filter ZNGB

通用背景过滤节点（残差层判定方法）：凸包铺满整张画布，并把其他实体的质心包在里面。

| 输入 | 说明 |
| --- | --- |
| `masks` / `images` | CropFormer 的批量输出 |
| `mask_threshold` | mask 二值化阈值，默认 `0.5` |
| `min_hull_coverage` | 残差层凸包至少覆盖多少画布，默认 `0.85` |
| `min_contain_ratio` | 残差层凸包至少包含多少其他实体质心，默认 `0.80` |

推荐先使用默认值。背景没删干净时把 `min_hull_coverage` 降到 `0.75`；若大主体
被误删，则提高到 `0.90`。

输出顺序为 `images`、`masks`。

### CropFormer Hybrid Filter ZNGB

同时使用残差层判定和棋盘格颜色判定。`union` 会删除任一方法命中的层；
`intersection` 只删除两种方法同时认定的层。两种方法都未命中时原样返回。

| 输入 | 说明 |
| --- | --- |
| `masks` / `images` | CropFormer 的批量输出 |
| `bboxes` | 可选，CropFormer 的 `BOUNDING_BOX`，与 masks 一一对应 |
| `combine_mode` | `union` / `intersection`，默认 `union` |
| 其余参数 | 分别对应残差层判定与棋盘格颜色判定 |

输出顺序为 `images`、`masks`、`bboxes`。被删除的层对应的 bbox 会一并去掉。

### CropFormer Edge Filter ZNGB

连接 `CropFormer ZNGB` 输出的 `masks` 和 `images`，删除背景等“同时覆盖多个画布边缘”的候选，保持剩余 image/mask 一一对应。

| 输入 | 说明 |
| --- | --- |
| `masks` / `images` | CropFormer 的批量输出 |
| `mask_threshold` | mask 二值化阈值 |
| `edge_margin` | 从画布四边向内检查的像素宽度，默认 `8` |
| `min_edge_coverage` | 一条边至少被 mask 覆盖多少才算有效触边，默认 `0.10` |
| `min_edge_sides` | 至少覆盖多少条边才删除，默认 `3` |


输出顺序为 `images`、`masks`。

## 安装

CropFormer 依赖 **detectron2** 与 mask2former 项目里的 **MSDeformAttn 自定义
CUDA 算子**，需要 C++/CUDA 编译环境（Windows 需安装 *Visual Studio Build
Tools* 的 Desktop C++ 组件，以及与 PyTorch 匹配的 CUDA Toolkit）。

用 **ComfyUI 所用的同一个 Python 解释器**运行安装脚本：

```powershell
& 'D:\conda-envs\comfyui-CU124-PY311\python.exe' install.py
```

脚本会：
1. `git clone` CropFormer 源码到 `third_party/Entity`；
2. 从源码安装 `detectron2`；
3. 编译 MSDeformAttn CUDA 算子。

每一步都可单独失败并给出提示，可反复运行。

### 下载权重

把 CropFormer 检查点放到 `models/cropformer/`，例如：

- `CropFormer_hornet_3x_03823a.pth`（Hornet‑L，质量最好）

下载地址：<https://huggingface.co/datasets/qqlu1992/Adobe_EntitySeg>
（`CropFormer_model/Entity_Segmentation/` 目录）。

### 源码位置

节点按以下顺序查找 CropFormer 源码根（含 `mask2former` 包的目录）：
1. 环境变量 `CROPFORMER_PATH`
2. `third_party/Entity/Entityv2/CropFormer`
3. `third_party/CropFormer`

## 许可

CropFormer 代码与模型遵循 **CC BY-NC 4.0**（仅限非商业用途）。
