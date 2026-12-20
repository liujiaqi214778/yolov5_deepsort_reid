# 实现架构设计（Implementation Architecture）

本文档详细阐述 `realtime-detect-reid` 的软件分层、**三级有界异步帧流水线**、**GPU 显存内零往返切图**、**视频流缓冲与时钟节拍控制（Frame Pacing）**以及二次开发扩展切入点。

---

## 1. 模块分层与目录拓扑

为了兼顾**极简可读性**与**算法二次迭代自由度**，项目彻底剥离了庞杂的训练框架（如数万行的 `FastReID` 与旧版拷贝式 `YOLOv5` 源码），采用现代 `src/` 包结构：

- **外部重型算子引擎走 `uv` 标准包依赖**：检测前端依赖官方 `ultralytics`（无缝支持 `YOLO26` / `YOLO11` / `ONNX` / `TensorRT` / `CoreML`），矩阵与匈牙利分配依赖 `numpy` / `scipy`，设备侧 RoI 裁剪依赖 `torch` / `torchvision`。
- **核心追踪状态机与按需 ReID 检索直接裁剪为自有源码**：全部核心逻辑仅约 **800 行高内聚 Python 代码**，零黑盒封装，可直接修改状态转移、代价矩阵与底库更新策略。

```text
src/person_reid/
├── config.py              # 全局强类型配置树 (Detector / Tracker / ReID / Gallery / Pipeline)
├── detector.py            # Ultralytics YOLO 检测封装（仅过滤 person 类、极小框与边缘边距计算）
├── tracker/
│   ├── kalman.py          # 8 维匀速卡尔曼滤波器 [cx, cy, a, h, vx, vy, va, vh]
│   ├── matching.py        # 向量化批量 IoU 矩阵计算 + SciPy 匈牙利线性分配
│   └── byte_tracker.py    # 两阶段纯几何关联追踪器 + 按需懒触发 ReID 状态机
├── reid/
│   ├── osnet.py           # 裁剪并入的自包含轻量 OSNet 推理骨干（兼容 Torchreid 官方预训练权重）
│   ├── extractor.py       # 基于 torchvision.ops.roi_align 的显存内批量切图与多后端特征提取
│   └── gallery.py         # 动态开放集行人特征底库（余弦检索、同帧互斥、EMA 更新、LRU 与持久化）
├── pipeline/
│   ├── pacer.py           # 单调时钟帧率节拍器（FramePacer）与实时流源识别
│   ├── source.py          # Stage 1: 异步视频采集线程（实时流丢旧保新 / 本地文件无损预取）
│   ├── sink.py            # Stage 3: 异步画框渲染、MP4 编码落盘与 FFmpeg RTSP/RTMP 推流线程
│   └── runner.py          # Stage 2: GPU 推理主流水级编排、跨平台 GUI 主线程分流与遥测统计
└── cli.py                 # 命令行参数解析与启动入口 (`uv run realtime-detect-reid`)
```

---

## 2. 三级有界异步帧流水线（消除 GPU 饥饿气泡）

在传统单线程串行实现中，`解码 → YOLO (GPU) → CPU 逐框切图 → ReID (GPU) → 卡尔曼匹配 → 大图画框 → 写盘/推流` 在同一线程内乒乓同步执行，导致 GPU 在超过 70% 的时间里空等 CPU I/O 与后处理。

本框架将端到端数据流拆解为通过**小容量有界队列（Bounded Queue，`maxsize=2~4`）**解耦的三级并发流水线：

```mermaid
flowchart LR
    subgraph S1["Stage 1: CaptureWorker (I/O 线程)"]
        IN["摄像头 / RTSP / MP4"] --> DEC["FFmpeg / OpenCV 解码<br/>vid_stride 跳帧抓包"]
    end

    DEC -->|"有界队列 Q1<br/>实时流: maxsize=2 丢旧保新<br/>本地文件: maxsize=4 无损阻塞"| S2

    subgraph S2["Stage 2: Inference Engine (GPU 流水级)"]
        YOLO["YOLO 行人检测"] --> TRK["两阶段 Kalman + IoU 追踪<br/>(~0.2ms 纯矩阵计算)"]
        TRK -->|"95%+ 常规帧<br/>无需 ReID"| SNAP["生成不可变 TrackOutput 快照"]
        TRK -->|"<5% 事件帧<br/>新轨迹确认 / 长遮挡重连"| ROI["GPU roi_align 显存内切图<br/>+ OSNet 批量特征提取"]
        ROI --> GAL["PersonGallery 同帧互斥检索<br/>动态扩展 ID + EMA 更新"]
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

### 关键性能优化设计

1. **有界小队列（`maxsize=2`）**：
   - 相比大缓冲队列（如 `maxsize=400` 导致数 GB 冷内存分配和十几秒画面滞后），`maxsize=2` 足以让前后级线程实现 100% 时间重叠，同时工作集常驻 CPU 高速缓存，内存占用恒定极低。
2. **显存内直接切图缩放（消除帧内 CPU↔GPU 往返）**：
   - 当某帧存在触发 ReID 的候选框时，`ReidExtractor.extract()` 将原图一次性上传至设备 Tensor，直接调用 `torchvision.ops.roi_align` 在 GPU 上一次性并发裁剪并双线性缩放到 `256×128`，紧接着在显存内完成归一化与 `OSNet` 批量前向推理，彻底消灭了 Python `for` 循环调用 `cv2.resize` 的同步气泡。
3. **跨线程零共享可变状态（天然契合 Free-Threaded Python `3.14t+`）**：
   - `MotionTracker` 内部的可变 `Track` 对象严格封闭在 Stage 2 线程内；向下游 Stage 3 投递的是轻量不可变快照 `TrackOutput`，且每帧图像缓冲移交后不再被上游读写，无需细粒度互斥锁即可安全并发（在标准 Python 与无 GIL 的 Free-Threaded Python 下均可稳定运行）。
4. **跨平台 GUI 主线程隔离**：
   - macOS（Cocoa）与部分桌面窗口系统要求 `cv2.imshow` / `cv2.waitKey` 必须在主线程执行。当开启 `--display` 时，Stage 2 自动切换为独立 `InferenceWorker` 后台线程，主线程仅负责从 `display_queue` 取已渲染帧刷新窗口；无头服务器模式（`--display` 关闭）则省去多余线程切换。

---

## 3. 视频流缓冲与播放帧率控制机制（Frame Pacing）

OpenCV 的 `VideoCapture.read()` 和 `VideoWriter.write()` 只是编解码迭代器，本身**没有播放时钟**。框架根据输入源类型与输出目标自动执行三套节拍策略（也可通过 `--pace {auto,on,off}` 手动覆盖）：

| 场景模式 | 输入队列策略 (`VideoSource`) | 输出时钟节拍 (`FramePacer`) | 行为效果 |
| :--- | :--- | :--- | :--- |
| **实时摄像头 / RTSP 流** | `maxsize=2` **丢旧保新（Drop-Oldest）** + 断流指数退避重连 | **关闭**（绝不人为 `sleep`） | 采集线程全速排空网卡/驱动缓冲区；若推理慢于摄像头帧率，自动丢弃过时帧，确保推理端永远拿到当前物理时刻的最新画面（零累积延迟）。 |
| **本地视频文件 → 离线导出 MP4** | `maxsize=4` **无损阻塞预取** | **关闭** | 以 GPU 最大吞吐全速跑完（如 120 FPS），不丢任何一帧；`VideoWriter` 写入准确的 `source_fps / vid_stride` 文件头，生成的 MP4 播放速度严格等于原视频 1.0x 原速。 |
| **本地视频文件 → 弹窗预览 / 模拟直播推流** | `maxsize=4` **无损阻塞预取** | **开启单调时钟对齐** | 基于 `time.perf_counter()` 计算第 $k$ 帧目标时刻 $t_0 + k / \text{fps}$；若推理快于原视频帧率则精准补齐差值睡眠，避免窗口画面变成 3~5 倍速快进。 |

---

## 4. 按需 ReID 状态机与动态特征底库细节

### 4.1 为什么不需要每帧提取 ReID？
在连续视频流中，相邻两帧间隔仅 33~40ms，行人的空间位移极小。依靠 **卡尔曼滤波匀速预测 + ByteTrack 两阶段高低分框 IoU 关联**：
- **Stage 1（高分框匹配）**：用置信度 $\ge \text{high\_thresh}$ 的清晰检测框匹配活跃轨迹与短时丢失轨迹；
- **Stage 2（低分框遮挡恢复）**：用置信度在 $[\text{low\_thresh}, \text{high\_thresh})$ 之间的半遮挡/运动模糊框恢复上一帧刚失配的轨迹。

这两步纯矩阵运算耗时不足 `0.2ms`，即可维持 95% 以上帧的连续轨迹身份。**ReID 神经网络仅在以下离散事件点被唤醒**：
1. **新轨迹首次转正**：`TENTATIVE` 连续命中 `n_init` 帧晋升为 `CONFIRMED`，且框距离画面边缘 $\ge \text{reid\_min\_edge\_margin}$（避免刚进画面边缘的半截残躯污染底库；若持续贴边超过宽限帧数则兜底放行）；
2. **长遮挡后重关联校验**：轨迹丢失超过 `reid_verify_lost_frames` 帧后重新通过 IoU 找回时，触发一次特征复核防止密集人群擦肩换号；
3. **可选周期刷新**：配置 `--reid-refresh N`（默认 `0` 关闭）时每 $N$ 帧更新一次外观原型。

### 4.2 同帧互斥检索与 EMA 动态底库（`PersonGallery`）
当候选轨迹触发特征检索时：
1. 收集当前帧所有其他在场活跃轨迹已持有的 `occupied_pids`；
2. 计算查询向量与底库所有 L2 归一化特征原型的余弦距离 $d = 1 - \cos(\theta)$，并将 `occupied_pids` 对应项距离置为 $+\infty$（**严格保证同一帧内绝不出现两个相同的 `person_id`**）；
3. 若最小距离 $\le \text{max\_cosine\_dist}$：找回历史身份（即使该行人曾离开画面数十分钟、本地 `track_id` 早已销毁重建），并按指数滑动平均更新原型：
   $$f_{\text{new}} = \text{Normalize}\big(m \cdot f_{\text{old}} + (1 - m) \cdot f_{\text{query}}\big)$$
4. 若最小距离 $> \text{max\_cosine\_dist}$：动态分配新的全局 `person_id` 入库（达到 `max_identities` 上限时按 LRU 淘汰最久未出现身份）。

---

## 5. 二次开发与迭代指南

1. **接入自定义训练的 ReID 模型（替代旧版 FastReID 依赖）**：
   - 你在任何现代训练框架（如 `CLIP-ReID`、`SOLIDER`、`TransReID`、`Torchreid` 或旧版 `FastReID`）训练好的模型，只需导出为 **TorchScript (`.ts` / `.jit.pt`)** 或 **ONNX (`.onnx`)**，启动时传入 `--reid-weights path/to/model.onnx` 即可无缝接入 GPU `roi_align` 流水线，无需改动业务代码。注意：PyTorch `2.16` 起已移除 `torch.jit`，TorchScript 权重仅支持 PyTorch `< 2.16`；在更新的 PyTorch 上请改用 `.pth` 或动态 batch 的 `.onnx`。
2. **调整 ReID 触发策略**：
   - 直接编辑 [`src/person_reid/tracker/byte_tracker.py`](../src/person_reid/tracker/byte_tracker.py) 中 `Track.update()` 与 `MotionTracker.update()` 末尾的 `reid_candidates` 筛选条件（例如增加基于框面积突变的遮挡检测触发）。
3. **扩展多摄像头跨镜联防（MTMC）**：
   - [`PersonGallery`](../src/person_reid/reid/gallery.py) 已与单路 `MotionTracker` 解耦。多路摄像头只需共享同一个加锁的 `PersonGallery` 实例（或对接 FAISS / pgvector / Milvus 向量库），即可实现跨摄像头全局 `person_id` 实时追踪。
4. **尝鲜无 GIL 的 Free-Threaded Python (`3.14t+`)**：
   - CLI 启动时会自动检测并打印 `sys._is_gil_enabled()` 状态。若需在全部依赖具备 `cp314t` 轮子的环境下测试无 GIL 多线程，只需执行 `uv python pin 3.14t && uv sync`。
