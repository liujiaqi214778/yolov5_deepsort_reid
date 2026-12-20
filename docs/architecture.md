# 实现架构设计（Implementation Architecture）

本文档详细阐述 `realtime-detect-reid` 的软件分层、**三级有界异步帧流水线**、**5 类风险感知按需 ReID 状态机**、**大模型蒸馏编码器与按模型隔离的特征底库**以及**视频流帧率节拍控制（Frame Pacer）**。

---

## 1. 模块分层与目录拓扑

项目将重型通用推理引擎（`ultralytics`、`timm`、`torch`、`torchvision`、`scipy`）交由 `uv` 标准依赖管理，而将最核心的**纯几何追踪状态机、风险触发门控与动态身份底库**保持为高内聚自有源码：

```text
src/person_reid/
├── config.py              # 5 大分类强类型配置树 (Detector / Tracker / ReID / Gallery / Pipeline)
├── detector.py            # 可配置目标检测封装（自动适配全系 YOLO 与 RT-DETR，过滤 person 类与边缘边距）
├── tracker/
│   ├── kalman.py          # 8 维匀速卡尔曼滤波器 [cx, cy, a, h, vx, vy, va, vh]
│   ├── matching.py        # 向量化批量 IoU 矩阵、SciPy 匈牙利分配与二义性边际门控 (Ambiguity Gating)
│   └── byte_tracker.py    # 零特征两阶段运动追踪器 + 分裂 / 擦肩分离 / 周期心跳等 5 类 ReID 触发器
├── reid/
│   ├── models.py          # 大模型蒸馏轻量编码器注册表 (DINOv2/v3, MobileCLIP2, TinyCLIP, EVA-02, TinyViT, OSNet)
│   ├── osnet.py           # 自包含轻量 OSNet 骨干（兼容 Torchreid 官方 MSMT17 预训练权重）
│   ├── extractor.py       # 基于 torchvision.ops.roi_align 的批量切图、模型专属归一化与多后端推理
│   └── gallery.py         # 按模型隔离的动态行人底库（联合匈牙利检索、同帧互斥、EMA 更新、自动加载/存储日志）
├── pipeline/
│   ├── events.py          # 增量 JSONL 结构化事件输出（person_id - 时间段 - camera_id）
│   ├── pacer.py           # 单调时钟帧率节拍器（FramePacer）与实时流源识别
│   ├── source.py          # Stage 1: 异步视频采集线程（实时流丢旧保新 / 本地文件无损预取）
│   ├── sink.py            # Stage 3: 异步画框渲染、MP4 编码落盘与 FFmpeg RTSP/RTMP 推流线程
│   └── runner.py          # Stage 2: GPU/MPS 推理编排、跨平台 GUI 主线程分流与退出自动持久化
└── cli.py                 # 分类命令行参数解析与启动入口 (`uv run realtime-detect-reid`)
```

---

## 2. 三级有界异步帧流水线（消除 GPU 饥饿气泡）

本框架将端到端数据流拆解为通过**小容量有界队列（Bounded Queue，`maxsize=2~4`）**解耦的三级并发流水线：

```mermaid
flowchart LR
    subgraph S1["Stage 1: CaptureWorker (I/O 线程)"]
        IN["摄像头 / RTSP / MP4"] --> DEC["FFmpeg / OpenCV 解码<br/>vid_stride 跳帧抓包"]
    end

    DEC -->|"有界队列 Q1<br/>实时流: maxsize=2 丢旧保新<br/>本地文件: maxsize=4 无损阻塞"| S2

    subgraph S2["Stage 2: Inference Engine (GPU / MPS 流水级)"]
        DET["YOLO / RT-DETR 检测"] --> TRK["纯几何两阶段 Kalman + IoU 追踪<br/>(~0.2ms 零图像特征)"]
        TRK -->|"90%+ 平稳帧<br/>跳过 ReID"| SNAP["生成不可变 TrackOutput 快照"]
        TRK -->|"命中 5 类触发事件<br/>且非重度重叠框"| ROI["roi_align 批量切图<br/>+ 蒸馏小模型批量提特征"]
        ROI --> GAL["PersonGallery 联合匈牙利检索<br/>特征优先裁决 / 动态扩展 ID / EMA"]
        GAL --> SNAP
    end

    SNAP -->|"有界队列 Q2 (maxsize=2)<br/>零共享可变状态"| S3

    subgraph S3["Stage 3: SinkWorker (编码输出线程)"]
        DRAW["绘制边框 / 全局 Person ID / HUD"] --> PACE["FramePacer 时钟节拍对齐"]
        PACE --> MP4["cv2.VideoWriter MP4"]
        PACE --> FFMPEG["FFmpeg libx264 RTSP/RTMP 推流"]
    end

    DRAW -.->|"display_queue (maxsize=2)<br/>macOS Cocoa 主线程安全"| GUI["MainThread cv2.imshow"]
```

---

## 3. 风险感知按需 ReID 状态机与“特征决定身份”准则

### 3.1 五类离散 ReID 触发事件
为了在不每帧提特征的前提下彻底解决纯物理跟踪的“重叠急停跟错人（惯性劫持）”、“擦肩交汇换号”和“慢速漂移”问题，`MotionTracker` 在纯几何矩阵层面实时监测以下 5 类事件：

1. **新轨迹首次确认（Initial Confirmation）**：`TENTATIVE` 轨迹连续命中 `n_init` 帧转正，且距离画面边缘 $\ge \text{reid\_min\_edge\_margin}$。
2. **二义性门控（Ambiguity Gating）**：在匈牙利 IoU 矩阵中同时检查同一轨迹的次优检测框与同一检测框的次优竞争轨迹；若存在竞争者（$\text{IoU}_{(2)} > 0.05$）且边际差 $\text{IoU}_{(1)} - \text{IoU}_{(2)} < \text{ambiguity\_margin}$，立即标记复核。
3. **近邻框分裂（Split Event）**：当一个未匹配高分新框出生在某条活跃已确认轨迹紧邻处（水平中心距 $\le \text{split\_proximity\_ratio} \times \bar{w}$ 且垂直高度重合 $\ge 0.4$）时，说明极可能发生了遮挡分离（如两人并排走后一人急停、一人继续走），**新框与旁边的老轨迹双双触发 ReID**。
4. **擦肩重叠与分离（Crossing Enter & Exit）**：当两条活跃轨迹彼此 $\text{IoU} \ge \text{overlap\_iou\_thresh}$ 时打上 `is_overlapped = True` 与 `pending_crossing_reid = True`——**重叠期间严禁切图跑 ReID 或更新 EMA**（避免半遮挡双人混合像素污染底库）；一旦后续帧双方分开至 $\text{IoU} \le \text{overlap\_exit\_iou}$，立即对干净全身框触发双方 ReID 校验。
5. **长失配重连与周期心跳（Lost Re-Verify & Periodic Heartbeat）**：断轨超过 `reid_verify_lost_frames` 重新接上，或每连续命中 `reid_refresh_interval` 帧时强制复核一次。

### 3.2 特征唯一决定身份与按模型隔离存储
- **联合匈牙利裁决与特征改绑**：同一帧触发多个候选框（如分裂或交汇分离后的两个框）时，`PersonGallery.assign_or_register()` 在排除同帧其他在场活跃 ID 后，对本帧所有查询向量与底库原型做**联合匈牙利最优匹配**。若某条轨迹新特征与原 ID 余弦距离超过 `max_cosine_dist`，立即推翻物理跟踪结果，改绑为新特征匹配到的身份或新建 ID。
- **按模型目录自动隔离持久化**：`ReidExtractor` 根据所选模型自动解析专属目录 `weights/reid/<model_key>/`，模型权重与特征库 `gallery.npz`（内含 `model_key` 与 `embed_dim` 元数据校验）同目录存放；启动与退出均输出显式 `[Gallery Load]` / `[Gallery Store]` 日志。

---

## 4. 视频流缓冲与播放帧率控制机制（Frame Pacing）

| 场景模式 | 输入队列策略 (`VideoSource`) | 输出时钟节拍 (`FramePacer`) | 行为效果 |
| :--- | :--- | :--- | :--- |
| **实时摄像头 / RTSP 流** | `maxsize=2` **丢旧保新（Drop-Oldest）** + 断流重连 | **关闭** | 持续排空底层缓冲，推理慢时自动丢弃旧帧，确保永远处理当前物理时刻最新画面。 |
| **本地视频文件 → 离线导出 MP4** | `maxsize=4` **无损阻塞预取** | **关闭** | 以硬件最高吞吐全速导出且不丢帧，`VideoWriter` 写入源视频原生帧率元数据。 |
| **本地视频文件 → 弹窗预览 / 模拟推流** | `maxsize=4` **无损阻塞预取** | **开启单调时钟对齐** | 基于 `time.perf_counter()` 精准补齐每帧时间间隔，保持 1.0x 原速播放。 |

---

## 5. 二次开发与迭代指南

1. **接入自定义 ReID 权重**：训练好的模型导出为动态 batch 的 **ONNX (`.onnx`，输入 `(batch, 3, H, W)`)** 或 `.pth`（注：PyTorch `>= 2.16` 已移除 `torch.jit`，不再支持 TorchScript `.ts`），通过 `--reid-weights` 传入即可自动建目录隔离存储底库。
2. **接入任意 HuggingFace `timm` 新模型**：直接传 `--reid-arch timm:<model_name>`，框架会自动探测该模型的输入均值/方差与输出特征维度。
