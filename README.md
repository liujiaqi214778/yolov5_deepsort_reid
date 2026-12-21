# Real-Time Detection & ReID

一个面向摄像头与网络视频流（RTSP / RTMP / 本地视频）的**极简、高性能实时目标检测、纯几何运动追踪、大模型蒸馏重识别（Person ReID）与动态特征检索框架**。

本项目摒弃了传统方案“每帧对所有检测框跑一遍 ReID 网络”以及“将数万行第三方训练框架源码拷入业务仓库”的沉重做法，采用 **可配置现代检测器（YOLO26..v8 / RT-DETR）+ 零特征纯几何两阶段运动追踪 + 风险/事件感知按需触发 ReID（大模型蒸馏小模型）+ 按模型隔离自动持久化的动态身份底库（Person Gallery）**，并通过 **三级有界异步帧流水线** 最大化吃满硬件算力。

详细的软件分层、异步线程流水线、GPU 零往返切图与帧率控制设计请参阅 👉 **[实现架构文档 (docs/architecture.md)](./docs/architecture.md)**。

---

## 核心特性

- **零特征纯几何帧间追踪 + 风险感知按需 ReID（跳过 90%+ 冗余特征推理）**：常规帧仅使用 `<0.2ms` 的卡尔曼滤波与 ByteTrack 两阶段 IoU 几何关联（**不提取任何图像特征**）；仅在**新轨迹确认、二义性门控竞争（Ambiguity Gating）、近邻框分裂（Split Event）、擦肩重叠分离（Crossing Event）或周期心跳（Heartbeat）**时才按需唤醒 ReID。
- **特征唯一决定身份**：行人本质由视觉特征唯一决定；当分裂、交汇分离或周期心跳发现轨迹当前特征与原绑定身份差异过大时，立即推翻物理跟踪惯性并按新特征重新检索/分配身份，杜绝“重叠急停跟错人”与慢速换号。
- **可配置大模型蒸馏轻量 ReID 注册表**：默认采用从 1.1B `DINOv2-g/14` 蒸馏的 `dinov2_vits14`，一行参数可切换 `MobileCLIP2-S0`、`TinyCLIP-8M`、`EVA-02-Tiny`、`TinyViT`、`DINOv3-ViT-S/16`、`OSNet` 或任意 `timm:<hf_model>` / `.onnx` 权重。
- **按模型目录隔离的特征库自动加载与存储**：不同 ReID 模型的特征自动存放在各自模型目录 `weights/reid/<reid-arch>/gallery.npz` 下，启动时自动检测加载、结束时自动落盘并打印 `[Gallery Load]` / `[Gallery Store]` 日志，彻底避免切换模型后特征维度冲突。
- **增量结构化轨迹台账输出（`人 - 时间段 - 摄像头ID`）**：运行期间以 JSON Lines（默认 `outputs/events.jsonl`）实时增量追加落盘每个行人的出现时间区间与摄像头标识（本地 MP4 默认 `camera_id=0`；行人离场超时立即 `flush` 一条记录，再次入镜自动生成新时段条目）。
- **三级有界异步帧流水线 & 智能帧率控制**：`CaptureWorker`（实时流 `maxsize=2` 丢旧保新零积压 / 本地文件无损预取）→ `GPU/MPS Inference`（`roi_align` 批量切图）→ `SinkWorker`（异步渲染、单调时钟 `FramePacer` 原速控帧、MP4 录制与 FFmpeg 推流）。

---

## 安装指南

本项目使用 [uv](https://docs.astral.sh/uv/) 管理 Python 环境与依赖（要求 Python `>= 3.11`）：

```bash
# 1. 克隆仓库并进入项目目录
git clone <your-repo-url>
cd realtime-detect-reid

# 2. 一键创建虚拟环境并同步依赖
uv sync

# （可选）若需加载自定义导出的 .onnx ReID 模型
uv sync --extra onnx

# （可选）若需使用 --rtsp-push 进行 RTSP/RTMP 实时推流，请确保系统已安装 ffmpeg
ffmpeg -version
```

> **模型与底库自动管理**：首次运行时，检测模型与所选 ReID 蒸馏模型权重会自动从官方源 / HuggingFace 下载并缓存至 `./weights/reid/<reid-arch>/`；每次运行结束会自动将该模型提取到的行人特征底库保存至 `./weights/reid/<reid-arch>/gallery.npz`，下次以同一模型启动时自动加载。

---

## 快速开始与使用指南

### 1. 本地视频实时弹窗预览（默认 `YOLO26n` + `DINOv2-ViT-S/14`，自动增量输出 `outputs/events.jsonl`）

```bash
uv run realtime-detect-reid --source ./demo.mp4 --display
```

增量生成的 `outputs/events.jsonl` 每行对应一条 `人 - 时间段 - 摄像头ID` 结构化记录（本地视频 `camera_id` 自动为 `0`）：
```json
{"person_id": 1, "start_time": "00:00:00.083", "end_time": "00:00:04.125", "duration_sec": 4.042, "camera_id": 0, "start_frame": 3, "end_frame": 100}
```

### 2. 切换不同大模型蒸馏 ReID 模型与检测器（导出结果 MP4）

```bash
# 使用苹果 MobileCLIP2-S0 (11.4M) + YOLO11s，全速离线导出 MP4
uv run realtime-detect-reid \
  --source ./demo.mp4 \
  --detector-weights yolo11s.pt \
  --reid-arch mobileclip2_s0 \
  --save-path ./outputs/result.mp4

# 使用 RT-DETR Transformer 检测器 + TinyCLIP-8M
uv run realtime-detect-reid \
  --source ./demo.mp4 \
  --detector-weights rtdetr-l.pt \
  --reid-arch tinyclip_8m \
  --display
```

### 3. 本机 USB 摄像头 / RTSP 监控流实时识别 + FFmpeg 推流转发

```bash
# 本机摄像头实时识别
uv run realtime-detect-reid --source 0 --display

# RTSP 拉流识别并推送至流媒体服务器
uv run realtime-detect-reid \
  --source "rtsp://admin:password@192.168.1.64:554/Streaming/Channels/1" \
  --rtsp-push "rtsp://your-stream-server:554/live/person_reid" \
  --detector-weights yolo26n.pt \
  --reid-arch dinov2_vits14
```

### 4. 加载自定义 `.pth` 或动态 Batch `.onnx` 权重

```bash
uv run realtime-detect-reid \
  --source ./demo.mp4 \
  --detector-weights ./weights/custom_yolo.pt \
  --reid-weights ./weights/custom_reid.onnx \
  --save-path ./outputs/custom_out.mp4
```

> **TorchScript 兼容性说明**：PyTorch `2.16` 起已移除 `torch.jit`，`.ts` / `.jit.pt` 权重仅能在 PyTorch `< 2.16` 下加载。在 PyTorch `>= 2.16`（本项目当前锁定的版本）上请使用内置模型名、`.pth` 或动态 batch 的 `.onnx`。

---

## 四大硬件平台纯 Python 加速指南（CUDA / ROCm / Apple MPS / Intel XPU）

本项目默认已通过 `torch.accelerator` 自动发现底层硬件，并在 **NVIDIA CUDA、AMD ROCm、Apple MPS、Intel XPU** 四大加速平台上**默认开启 `FP16` 半精度推理**。在不脱离纯 Python 环境的前提下，各平台可按以下方式进一步榨干硬件性能（检测模型占每帧 80%+ 算力，优先加速检测器收益最大）：

### 1. NVIDIA GPU（`CUDA`）
- **开箱状态**：默认自动启用 `cuda:0` + Tensor Core `FP16`。
- **纯 Python 进阶加速（TensorRT `.engine`）**：在 Python 环境安装 `tensorrt` 后直接导出 `.engine`，`Ultralytics AutoBackend` 会在 Python 内自动切换至 TensorRT C++ 运行时执行算子融合：
  ```bash
  uv pip install tensorrt
  uv run --no-sync yolo export model=yolo26n.pt format=engine half=True
  uv run --no-sync realtime-detect-reid --detector-weights yolo26n.engine --source ./demo.mp4
  ```

### 2. AMD GPU（`ROCm` / HIP）
- **开箱状态**：PyTorch 的 ROCm 版本复用 `cuda` 设备命名空间（`device.type == "cuda"`，`torch.version.hip` 非空）。在 Linux 安装对应 ROCm 版 `torch` / `torchvision` wheel 后，框架**自动启用 `cuda:0` + AMD Matrix Core / WMMA `FP16` 半精度**，无需改任何参数。
- **纯 Python 进阶加速**：对于固定尺寸输入模型可使用 PyTorch Inductor（内置 ROCm Triton 后端）做算子融合，或导出 `.onnx` 搭配 `onnxruntime-rocm`（`ROCMExecutionProvider` / `MIGraphXExecutionProvider`）。

### 3. Apple Silicon M 系列芯片（`MPS` + `CoreML` 神经网络引擎 ANE）
- **开箱状态**：默认自动启用 `mps` + Metal GPU `FP16`。
- **纯 Python 进阶加速（CoreML `.mlpackage` 唤醒 ANE 异构分流）**：PyTorch `mps` 仅能调用苹果 GPU，无法调用专门加速矩阵/卷积的 **Apple Neural Engine (ANE)**。导出为 `.mlpackage` 后，`Ultralytics` 在 Python 内通过 `coremltools` 底层桥接苹果系统级 `CoreML.framework`，将每帧必跑的检测模型卸载到 **ANE (`CPU_AND_NE`)** 执行，同时把 Metal GPU 留给按需触发的 ReID 模型：
  ```bash
  # 注：截至 coremltools 9.0，官方仅提供 Python <= 3.13 的 macOS arm64 原生 C++ 扩展轮子
  # （在 Python 3.14 下 pip 会回退安装缺少 BlobWriter / libcoremlpython 的纯 Python 轮子）。
  # 若需体验 CoreML ANE 加速，可在 Python 3.12/3.13 虚拟环境下执行：
  uv venv --python 3.13 .venv-coreml && source .venv-coreml/bin/activate
  uv pip install -e . coremltools
  yolo export model=yolo26n.pt format=coreml half=True
  realtime-detect-reid --detector-weights yolo26n.mlpackage --source ./demo.mp4
  ```

### 4. Intel Arc 独显 / 至强 GPU / Core Ultra 核显（`Intel XPU`）
- **开箱状态**：PyTorch `>= 2.4` 已原生内置 `xpu` 后端，`torch.accelerator` 会自动识别 `xpu:0` 并默认开启 Intel XMX 硬件 `FP16`。
- **纯 Python 进阶加速（OpenVINO）**：安装纯 Python 包 `openvino` 并导出 IR 模型目录，`Ultralytics` 会通过 OpenVINO 运行时自动调用 Intel iGPU / dGPU（甚至酷睿 Ultra 内置的 `NPU`）：
  ```bash
  uv pip install openvino
  uv run --no-sync yolo export model=yolo26n.pt format=openvino half=True
  uv run --no-sync realtime-detect-reid --detector-weights yolo26n_openvino_model --device xpu --source ./demo.mp4
  ```

---

## 可配置模型清单

### 1. ReID 特征提取模型列表（大模型蒸馏轻量模型 & 经典基线）

通过 `--reid-arch <配置标识>` 即可切换（此外还支持传入 `timm:<任意HuggingFace_timm模型名>`）：

| 配置标识 (`--reid-arch`) | 模型名称与蒸馏教师（Teacher） | 提出时间 | 论文链接 | 官方仓库 | HuggingFace 权重链接 | 模型大小 / 特征维度 | 默认距离阈值 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`dinov2_vits14`** *(默认)* | **DINOv2 ViT-S/14**<br>（从 1.1B `DINOv2-ViT-g/14` 自监督蒸馏） | 2023.04<br>(TMLR 2024) | [arXiv:2304.07193](https://arxiv.org/abs/2304.07193) | [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) | [timm/vit_small_patch14_dinov2.lvd142m](https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m) | **22.1M** / `384-D`<br>*(252×126 输入)* | `0.35` |
| **`mobileclip2_s0`** | **MobileCLIP2-S0 (`FastViT-MCi0`)**<br>（从 `CLIP ViT-H/14 + ViT-g/14` 多师强化蒸馏） | 2024.06 /<br>2025.08 (v2) | [arXiv:2508.20691](https://arxiv.org/abs/2508.20691) | [apple/ml-mobileclip](https://github.com/apple/ml-mobileclip) | [timm/fastvit_mci0.apple_mclip2_dfndr2b](https://huggingface.co/timm/fastvit_mci0.apple_mclip2_dfndr2b) | **11.4M** / `512-D`<br>*(重参数化极速)* | `0.26` |
| **`tinyclip_8m`** | **TinyCLIP ViT-8M/16**<br>（从 `CLIP ViT-B/16` 亲和度模仿+权重继承蒸馏） | 2023.10<br>(ICCV 2023) | [arXiv:2309.12314](https://arxiv.org/abs/2309.12314) | [microsoft/Cream](https://github.com/microsoft/Cream/tree/main/TinyCLIP) | [timm/vit_xsmall_patch16_clip_224.tinyclip_yfcc15m](https://huggingface.co/timm/vit_xsmall_patch16_clip_224.tinyclip_yfcc15m) | **8.3M** / `512-D` | `0.26` |
| **`tinyclip_39m`** | **TinyCLIP ViT-39M/16**<br>（从 `CLIP ViT-B/16` 蒸馏中号版） | 2023.10<br>(ICCV 2023) | [arXiv:2309.12314](https://arxiv.org/abs/2309.12314) | [microsoft/Cream](https://github.com/microsoft/Cream/tree/main/TinyCLIP) | [timm/vit_medium_patch16_clip_224.tinyclip_yfcc15m](https://huggingface.co/timm/vit_medium_patch16_clip_224.tinyclip_yfcc15m) | **38.6M** / `512-D` | `0.26` |
| **`eva02_tiny`** | **EVA-02-Tiny**<br>（从 1.0B `EVA-CLIP` 掩码图像建模 MIM 蒸馏） | 2023.03<br>(IVC 2024) | [arXiv:2303.11331](https://arxiv.org/abs/2303.11331) | [baaivision/EVA](https://github.com/baaivision/EVA) | [timm/eva02_tiny_patch14_224.mim_in22k](https://huggingface.co/timm/eva02_tiny_patch14_224.mim_in22k) | **5.5M** / `192-D` | `0.30` |
| **`tinyvit_5m`** | **TinyViT-5M**<br>（从大型 `CLIP/Florence` 稀疏 Logits 蒸馏） | 2022.10<br>(ECCV 2022) | [arXiv:2207.010666](https://arxiv.org/abs/2207.10666) | [microsoft/Cream](https://github.com/microsoft/Cream/tree/main/TinyViT) | [timm/tiny_vit_5m_224.dist_in22k](https://huggingface.co/timm/tiny_vit_5m_224.dist_in22k) | **5.1M** / `320-D` | `0.30` |
| **`tinyvit_11m`** | **TinyViT-11M**<br>（从大型 `CLIP/Florence` 稀疏 Logits 蒸馏） | 2022.10<br>(ECCV 2022) | [arXiv:2207.10666](https://arxiv.org/abs/2207.10666) | [microsoft/Cream](https://github.com/microsoft/Cream/tree/main/TinyViT) | [timm/tiny_vit_11m_224.dist_in22k](https://huggingface.co/timm/tiny_vit_11m_224.dist_in22k) | **10.5M** / `448-D` | `0.30` |
| **`dinov3_vits16`** | **DINOv3 ViT-S/16**<br>（从 7B `DINOv3-ViT-7B` 蒸馏，需配置 `HF_TOKEN`） | 2025.08 | [Meta DINOv3](https://github.com/facebookresearch/dinov3) | [facebookresearch/dinov3](https://github.com/facebookresearch/dinov3) | [timm/vit_small_patch16_dinov3.lvd1689m](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m) | **21.6M** / `384-D`<br>*(256×128 输入)* | `0.35` |
| **`osnet_x1_0` .. `x0_25`** | **OSNet** (`x1_0` / `x0_75` / `x0_5` / `x0_25`)<br>（经典 `MSMT17` 监督训练轻量 ReID CNN） | 2019.10<br>(ICCV 2019) | [arXiv:1905.00953](https://arxiv.org/abs/1905.00953) | [KaiyangZhou/deep-person-reid](https://github.com/KaiyangZhou/deep-person-reid) | [kaiyangzhou/osnet](https://huggingface.co/kaiyangzhou/osnet) | **0.2M~2.2M** / `512-D` | `0.32` |

### 2. 目标检测模型列表（YOLO 家族 & Transformer 检测器）

通过 `--detector-weights <权重名>`（兼容别名 `--yolo-weights`）切换，自动识别架构并过滤 `person`（COCO class 0）：

| 模型系列 | 可选权重配置 (`n / s / m / l / x`) | 提出时间 & 架构特点 | 是否免 NMS | 适用场景建议 |
| :--- | :--- | :--- | :--- | :--- |
| **YOLO26** *(默认)* | `yolo26n.pt` / `yolo26s.pt` / `yolo26m.pt` / `yolo26l.pt` / `yolo26x.pt` | 2025–2026 · 边缘端到端优化、去 DFL | **是 (NMS-Free)** | 实时摄像头 / 边缘设备首选，`yolo26n.pt` 仅 5.3MB，延迟最低。 |
| **YOLO11** | `yolo11n.pt` / `yolo11s.pt` / `yolo11m.pt` / `yolo11l.pt` / `yolo11x.pt` | 2024.09 · C3k2 + C2PSA 工业稳定基线 | 否 | 通用监控视频流精度与速度平衡极佳。 |
| **YOLO12** | `yolo12n.pt` / `yolo12s.pt` / `yolo12m.pt` / `yolo12l.pt` / `yolo12x.pt` | 2025.02 · 区域注意力（Area-Attention + R-ELAN） | 否 | 复杂遮挡场景召回更高，建议在独立 GPU / MPS 上使用。 |
| **YOLOv10** | `yolov10n.pt` / `yolov10s.pt` / `yolov10m.pt` / `yolov10b.pt` / `yolov10l.pt` | 2024.05 (NeurIPS) · 一致双重分配无 NMS | **是 (NMS-Free)** | 减少密集人群 NMS 误抑制。 |
| **YOLOv9 / YOLOv8** | `yolov9t.pt` / `yolov9s.pt` / `yolov8n.pt` / `yolov8s.pt` | 2023–2024 · GELAN / C2f Anchor-Free | 否 | 兼容海量社区预训练与自定义微调 `.pt` 权重。 |
| **RT-DETR** *(非 YOLO)* | `rtdetr-l.pt` / `rtdetr-x.pt` | 2024 (CVPR) · 百度实时 DETR 纯 Transformer | **是 (NMS-Free)** | 全局自注意力大视野，高算力 GPU 下密集拥挤人群表现优异。 |

---

## 全量配置项与超参数说明（按模块分类）

所有超参数均集中定义于 [`src/person_reid/config.py`](./src/person_reid/config.py)，并全部映射为对应的命令行参数：

### 1. 目标检测配置（Object Detection — `DetectorConfig`）

| CLI 参数 | 配置字段 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `--detector-weights` (`--yolo-weights`) | `weights` | `"yolo26n.pt"` | 检测模型权重名或本地路径（支持全系 YOLO 及 `rtdetr-*.pt`） |
| `--img-size` | `img_size` | `640` | 检测器前向推理输入分辨率（像素） |
| `--conf-thres` | `conf_thres` | `0.20` | 检测器底层最低置信度门槛（保留 `0.20~0.50` 低分框供跟踪第二阶段恢复半遮挡目标） |
| `--iou-thres` | `iou_thres` | `0.60` | 检测器 NMS 交并比阈值（对原生 NMS-Free 模型无额外开销） |
| `--min-box-area` | `min_box_area` | `400.0` | 过滤极小背景误检框的最小像素面积（`宽 × 高`） |

### 2. 目标跟踪与风险事件触发配置（Motion Tracking & Event Triggers — `TrackerConfig`）

| CLI 参数 | 配置字段 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `--high-thresh` | `high_thresh` | `0.50` | 第一阶段主关联与新轨迹创建的置信度阈值 |
| `--low-thresh` | `low_thresh` | `0.20` | 第二阶段低分半遮挡框恢复关联的最低置信度（默认跟随 `--conf-thres`） |
| `--match-iou-thresh` | `match_iou_thresh` | `0.30` | 第一阶段（已确认/短时失配轨迹 vs 高分检测框）最小匹配 IoU 阈值 |
| `--low-match-iou-thresh` | `low_match_iou_thresh` | `0.50` | 第二阶段（刚失配活跃轨迹 vs 低分遮挡框）最小匹配 IoU 阈值 |
| `--tentative-iou-thresh` | `tentative_iou_thresh` | `0.30` | 第三阶段（待确认新轨迹 vs 剩余高分框）最小匹配 IoU 阈值 |
| `--n-init` | `n_init` | `3` | 待确认轨迹连续命中多少帧后正式转正（`CONFIRMED`）并触发首次 ReID |
| `--max-age` | `max_age` | `30` | 轨迹连续丢框多少帧后销毁本地运动轨迹（底库中的全局 `Person ID` 不受影响） |
| `--ambiguity-margin` | `ambiguity_margin` | `0.10` | **二义性门控**：匈牙利匹配最优与次优候选 IoU 差值小于该阈值时判定存在近身竞争，触发 ReID 复核（`0` 关闭） |
| `--split-proximity` | `split_proximity_ratio` | `1.20` | **框分裂事件（Split Event）**：新框出生在老轨迹水平中心距 `ratio × 平均框宽` 内（且垂直重叠 $\ge 0.4$）时，新老双框均触发 ReID 防惯性劫持（`0` 关闭） |
| `--overlap-iou` | `overlap_iou_thresh` | `0.25` | **擦肩交汇进入（Crossing Enter）**：两条活跃轨迹框 IoU $\ge$ 该值时标记为重叠状态，期间暂缓混合切图与 EMA 更新 |
| `--overlap-exit-iou` | `overlap_exit_iou` | `0.05` | **擦肩交汇分离（Crossing Exit）**：曾重叠的轨迹在彼此 IoU $\le$ 该值彻底分开时，自动触发双方 ReID 身份校验 |
| `--reid-verify-lost` | `reid_verify_lost_frames` | `15` | 轨迹断更超过多少帧后重新通过几何接上时，强制触发一次 ReID 身份核验 |
| `--reid-refresh` | `reid_refresh_interval` | `60` | **周期心跳复核（Heartbeat）**：连续稳定跟踪每满 $N$ 帧触发一次 ReID，若特征剧变则以新特征为准改绑身份（`0` 关闭） |
| `--reid-edge-margin` | `reid_min_edge_margin` | `8.0` | 触发 ReID 要求框距离画面四边的最小安全像素边距（避免刚入画面的半截身体污染底库） |
| `--reid-edge-grace` | `reid_edge_grace_hits` | `5` | 目标持续贴边行走超过多少帧后，不再等待边距直接兜底放行 ReID 提取 |

### 3. ReID 特征提取配置（ReID Feature Extraction — `ReidConfig`）

| CLI 参数 | 配置字段 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `--reid-arch` (`--reid-model`) | `arch` | `"dinov2_vits14"` | 内置蒸馏/轻量 ReID 模型标识（见上方清单）或 `timm:<hf_model>` |
| `--reid-weights` | `weights_path` | `None` | 自定义本地 `.pth` 或动态 Batch `.onnx` 权重路径（指定后优先于 `--reid-arch` 在线权重） |
| `--weights-dir` | `weights_dir` | `"weights"` | 按模型分目录缓存权重与特征底库 `weights/reid/<model_key>/` 的根目录 |
| `--reid-height` | `input_height` | `None` | 手动覆盖 ReID 裁剪高度（默认 `None` 自动采用所选模型最优预设高度，如 `252` / `256` / `224`） |
| `--reid-width` | `input_width` | `None` | 手动覆盖 ReID 裁剪宽度（默认 `None` 自动采用所选模型最优预设宽度，如 `126` / `256` / `224`） |

### 4. 特征检索与动态底库配置（Feature Retrieval & Gallery — `GalleryConfig`）

| CLI 参数 | 配置字段 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `--max-cosine-dist` | `max_cosine_dist` | `None` *(按模型校准)* | 判定为同一人的最大余弦距离（`1 - cos_sim`）；超出该阈值即判定非同一人（改绑其他匹配 ID 或新建 ID）。`None` 时自动取当前模型的推荐阈值 |
| `--ema-momentum` | `ema_momentum` | `0.85` | 命中本人且无框重叠时的特征指数滑动平均系数 $m$（$f_{\text{new}} = \text{norm}(m f_{\text{old}} + (1-m) f_{\text{curr}})$；设为 `1.0` 则冻结为纯静态特征） |
| `--max-identities` | `max_identities` | `1000` | 底库最大保留人数上限，超出时按最近最少出现（LRU）淘汰 |
| `--gallery-path` | `gallery_path` | `None` | 手动指定 `.npz` 底库文件路径（默认自动定位到 `<weights-dir>/reid/<model_key>/gallery.npz`） |
| `--no-persist-gallery` | `persist_gallery` | `True` *(传参置 False)* | 关闭启动时自动从模型目录加载底库及退出时自动保存底库的行为 |

### 5. 视频流与异步流水线配置（Stream & Async Pipeline — `PipelineConfig`）

| CLI 参数 | 配置字段 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `--source` | `source` | `"0"` | 输入源：本地视频文件、摄像头索引（`"0"`）或 `rtsp://` / `rtmp://` 网络流 |
| `--device` | `device` | `"auto"` | 计算设备：`auto`（基于 `torch.accelerator` 自动识别 `cuda:0` [含 ROCm] / `xpu:0` / `mps` / `cpu`） |
| `--no-half` | `half` | `True` *(传参置 False)* | 在 `CUDA`、`ROCm`、`Apple MPS`、`Intel XPU` 四大加速平台上默认启用 `FP16` 半精度推理；传入 `--no-half` 强制使用 `FP32` |
| `--vid-stride` | `vid_stride` | `1` | 输入视频抽帧步长（`>1` 时在解封装层调用 `grab()` 快速跳帧） |
| `--capture-queue-size` | `capture_queue_size` | `2` | Stage 1 采集有界队列容量（实时流满时自动丢弃最旧帧保证零延迟） |
| `--sink-queue-size` | `sink_queue_size` | `2` | Stage 3 异步渲染/写盘/推流有界队列容量 |
| `--pace` | `pace_playback` | `"auto"` | 本地视频帧率节拍控制：`auto`（弹窗预览或推流时按 1.0x 原速控帧；纯离线保存 MP4 时不限速全速导出）、`on`、`off` |
| `--display` | `display` | `False` | 开启实时可视化窗口（主线程安全渲染，按 `q` 退出） |
| `--save-path` | `save_path` | `None` | 导出带标注框与 HUD 状态栏的结果 MP4 路径 |
| `--rtsp-push` | `rtsp_push_url` | `None` | 启动后台 FFmpeg 进程实时推送至目标 RTSP / RTMP 地址 |
| `--show-det-boxes` | `show_det_boxes` | `False` | 叠加绘制原始灰色检测框（便于调试对比检测与跟踪结果） |
| `--log-interval` | `log_interval` | `100` | 终端打印实时 FPS、底库人数与 ReID 跳过率的帧间隔（`0` 静默） |
| `--events-path` | `events_path` | `"outputs/events.jsonl"` | 增量保存 `人 - 时间段 - 摄像头ID` 结构化记录的 JSONL 文件路径 |
| `--no-events` | `events_path=None` | `False` | 关闭增量结构化轨迹事件输出 |
| `--camera-id` | `camera_id` | `None` *(MP4 默认 0)* | 写入事件记录的摄像头标识（本地视频文件自动输出 `0`，摄像头/流默认取设备编号或流地址，可手动指定） |
| `--session-gap` | `session_gap_sec` | `1.5` | 行人离开画面超过多少秒后立即闭合当前出现时间段并增量 `flush` 落盘（后续重入将产生新时段条目） |

---

## 核心算法流程（及与经典 DeepSORT 的本质差异）

> **与经典 DeepSORT 的核心区别（为什么常规帧完全不提取图像特征）**：
> - **经典 DeepSORT 的瓶颈**：DeepSORT 的级联匹配（Matching Cascade）依赖外观余弦距离矩阵，因此**每一帧都必须先把所有检测框裁剪下来跑一遍 ReID 神经网络提取特征**——哪怕画面里几个人隔得很远、各自平稳走路，90% 以上的算力也被消耗在重复提特征上。
> - **本项目的做法（纯几何极速跟踪 + 风险事件按需唤醒 ReID + 特征决定身份）**：在 `24~30 FPS` 连续视频流中，我们的运动跟踪器 `MotionTracker` **连原图像素都不接收**，仅凭检测框输出的 `[x1, y1, x2, y2, score]` 5 个数值运行卡尔曼匀速预测与 ByteTrack 高低分两阶段 IoU 关联（单帧 `<0.2ms`）。**只有当物理几何出现二义性或关键状态切换时，才唤醒蒸馏大模型提取视觉特征，并以视觉特征作为判定行人身份的最终权威。**

```mermaid
flowchart TD
    A["输入视频帧"] --> B["目标检测 (YOLO26..v8 / RT-DETR)<br/>输出行人框 [x1,y1,x2,y2,score]"]
    B --> C["纯几何两阶段运动跟踪 (0 图像特征开销)<br/>Stage 1: 高分框 Kalman + IoU 匹配 (含二义性门控检测)<br/>Stage 2: 低分半遮挡框二次 IoU 恢复"]
    C --> D{"是否命中 5 类 ReID 触发事件？<br/>1. 新轨迹满 n_init 转正<br/>2. 二义性门控 (最优-次优 IoU < margin)<br/>3. 框分裂 (Split 新老双框同测)<br/>4. 擦肩重叠后彻底分离 (Crossing Exit)<br/>5. 长失配重连 / 每 N 帧周期心跳"}
    D -- "否 (90%+ 平稳常规帧)" --> E["直接沿用轨迹当前 Global Person ID<br/>(0 次 ReID 网络推理)"]
    D -- "是 (且当前非重度重叠框)" --> F["roi_align 批量裁剪缩放<br/>+ 蒸馏小模型 (DINOv2 / MobileCLIP2 等) 提特征"]
    F --> G["PersonGallery 同帧联合匈牙利检索<br/>(屏蔽同帧其他未重检在场 ID)"]
    G --> H{"余弦距离 ≤ 模型阈值？"}
    H -- "命中本人或找回历史熟人" --> I["绑定/纠正为匹配 Global Person ID<br/>(非重叠状态下做 EMA 平滑修正)"]
    H -- "差异过大 (> 阈值：换人或新面孔)" --> J["推翻旧跟踪绑定，动态分配新 Global Person ID<br/>写入该模型专属特征底库"]
    E & I & J --> K["异步输出追踪框 (退出时自动存储至 weights/reid/<model>/gallery.npz)"]
```

---

## 实现架构

关于**三级有界异步帧流水线（Capture / GPU Inference / Sink）**、**消除 CPU↔GPU 乒乓空闲气泡的显存切图设计**、**实时流丢旧保新 vs 本地视频单调时钟控速（Frame Pacer）**以及**二次开发指南**，请阅读独立架构文档：

- 📐 **[实现架构设计详解 (`docs/architecture.md`)](./docs/architecture.md)**

---

## 前沿相关框架对比

| 框架 / 项目 | 架构类型 | ReID 触发频率 | 跨离场长时身份底库 (`Gallery`) | 与本项目的核心差异 |
| :--- | :--- | :--- | :--- | :--- |
| **本项目 (`realtime-detect-reid`)** | **可配置检测 + 纯几何追踪 + 风险事件触发蒸馏 ReID + 模型隔离动态底库** | **风险/事件按需触发**<br>（跳过 90%+ 帧） | **原生支持**<br>（按模型目录自动加载/落盘 + 分裂/交叉/心跳纠偏 + 同帧互斥） | 兼顾纯几何追踪的超高帧率与视觉特征的权威身份裁决，彻底解决单纯运动跟踪重叠急停换号与传统 DeepSORT 每帧提特征慢的两难。 |
| **[BoxMOT](https://github.com/mikel-brostrom/boxmot)** | 插件化 Detector + ReID Encoder + Tracker（BoT-SORT / BoostTrack / StrongSORT） | **每帧全量提取** | 不内置跨离场开放集持久化 Gallery | 每帧对全部框提特征算力开销大，行人离开超过 `max_age` 再回来会分配新 ID。 |
| **[Ultralytics Native Track](https://github.com/ultralytics/ultralytics)** | 单库一体化 `model.track()`（内置 ByteTrack / BoT-SORT） | ByteTrack 无 ReID；BoT-SORT 开启后**每帧提取** | 不支持 | 适合短时轨迹号快速调用，缺乏开放集底库检索、分裂/交叉纠偏与同帧全局 ID 互斥。 |
| **[Roboflow Trackers](https://github.com/roboflow/trackers) + [re-ID](https://github.com/roboflow/re-ID) + [Supervision](https://github.com/roboflow/supervision)** | 检测器无关的组合式视觉管道（Apache-2.0） | 开启外观融合时**每帧提取** | 不内置动态开放集身份库 | 组件化与统计可视化优秀，同样聚焦帧间关联而非事件触发式全局身份检索。 |
| **[SeqNet](https://github.com/serend1p1ty/SeqNet) / [PSTR](https://github.com/JialeCao001/PSTR) / [FairMOT](https://github.com/ifzhang/FairMOT)** | **端到端联合网络**<br>（单骨干一次前向同时输出框与稠密 ReID 特征） | **每帧强制全图计算** | SeqNet/PSTR 面向静态图库；FairMOT 仅短时追踪 | 无法跳过常规帧的 ReID 计算，且检测与 ReID 共享特征存在优化目标冲突，换模型灵活性低。 |
| **[NVIDIA DeepStream](https://github.com/NVIDIA-AI-IOT/deepstream_python_apps)** | C++/CUDA GStreamer 硬件零拷贝流水线（`NvDCF` + TensorRT ReID） | 追踪器内部每帧或周期提取 | 需额外对接外部 MTMC 微服务 | 多路 RTSP 工业吞吐天花板，但强绑定 NVIDIA 硬件与 GStreamer 生态。 |

---

## 依赖与参考开源仓库

- **[ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)**：现代实时目标检测推理引擎（YOLO26 / YOLO11 / YOLO12 / RT-DETR）。
- **[huggingface/pytorch-image-models (`timm`)](https://github.com/huggingface/pytorch-image-models)**：统一加载 HuggingFace 上的大模型蒸馏轻量视觉编码器。
- **[facebookresearch/dinov2](https://github.com/facebookresearch/dinov2)** & **[facebookresearch/dinov3](https://github.com/facebookresearch/dinov3)**：自监督视觉基座大模型及其蒸馏轻量 ViT-Small 权重来源。
- **[apple/ml-mobileclip](https://github.com/apple/ml-mobileclip)**：多教师强化蒸馏的端侧高速视觉编码器 `MobileCLIP2-S0` 来源。
- **[microsoft/Cream (`TinyCLIP` & `TinyViT`)](https://github.com/microsoft/Cream)** & **[baaivision/EVA (`EVA-02`)](https://github.com/baaivision/EVA)**：亲和度蒸馏与掩码图像建模蒸馏轻量 ViT 模型来源。
- **[ifzhang/ByteTrack](https://github.com/ifzhang/ByteTrack)** & **[nwojke/deep_sort](https://github.com/nwojke/deep_sort)**：高低分两阶段纯几何关联与 8 维卡尔曼滤波参考。
- **[KaiyangZhou/deep-person-reid (`Torchreid`)](https://github.com/KaiyangZhou/deep-person-reid)**：经典轻量 `OSNet` 网络结构与 `MSMT17` 权重来源。

---

## 相关学术论文引用

1. **DINOv2** — Oquab, M., et al. (2024). *DINOv2: Learning robust visual features without supervision*. Transactions on Machine Learning Research (TMLR). https://arxiv.org/abs/2304.07193
2. **MobileCLIP / MobileCLIP2** — Vasu, P. K. A., et al. (2024/2025). *MobileCLIP: Fast image-text models through multi-modal reinforced training*. CVPR 2024 / TMLR 2025. https://arxiv.org/abs/2311.17049
3. **TinyCLIP** — Wu, K., et al. (2023). *TinyCLIP: CLIP distillation via affinity mimicking and weight inheritance*. ICCV 2023. https://arxiv.org/abs/2309.12314
4. **EVA-02** — Fang, Y., et al. (2024). *EVA-02: A visual representation for neon genesis*. Image and Vision Computing. https://arxiv.org/abs/2303.11331
5. **TinyViT** — Wu, K., et al. (2022). *TinyViT: Fast pretraining distillation for small vision transformers*. ECCV 2022. https://arxiv.org/abs/2207.10666
6. **ByteTrack** — Zhang, Y., et al. (2022). *ByteTrack: Multi-object tracking by associating every detection box*. ECCV 2022. https://arxiv.org/abs/2110.06864
7. **DeepSORT** — Wojke, N., Bewley, A., & Paulus, D. (2017). *Simple online and realtime tracking with a deep association metric*. ICIP 2017. https://arxiv.org/abs/1703.07402
8. **Assignment Ratio / Margin Gating** — Lowe, D. G. (2004). *Distinctive image features from scale-invariant keypoints*. International Journal of Computer Vision (IJCV).
9. **OSNet** — Zhou, K., Yang, Y., Cavallaro, A., & Xiang, T. (2019). *Omni-scale feature learning for person re-identification*. ICCV 2019. https://arxiv.org/abs/1905.00953
