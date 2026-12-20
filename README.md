# Real-Time Detection & ReID

一个面向摄像头与网络视频流（RTSP / RTMP / 本地视频）的**极简、高性能实时行人检测、运动追踪、重识别（Person ReID）与动态特征检索框架**。

本项目摒弃了传统方案“每帧对所有检测框跑一遍重型 ReID 网络”以及“将数万行第三方训练框架源码拷入业务仓库”的沉重做法，采用 **现代轻量 YOLO 检测 + 两阶段纯几何运动关联 + 事件按需触发 GPU 显存内切图 ReID + 动态开放集身份底库（Global Person Gallery）** 的极简架构，并通过 **三级有界异步帧流水线** 最大化吃满硬件算力。

详细的软件分层、异步线程流水线、GPU 零往返切图与帧率控制设计请参阅 👉 **[实现架构文档 (docs/architecture.md)](./docs/architecture.md)**。

---

## 核心特性

- **按需懒触发 ReID（跳过 95%+ 冗余特征推理）**：帧间连续追踪仅使用 `<0.2ms` 的卡尔曼滤波与 ByteTrack 高低分两阶段 IoU 几何关联；**仅当新轨迹稳定确认或长时遮挡重连时**才按需唤醒 ReID 提取特征。
- **动态开放集全局身份底库（Dynamic Person Gallery）**：支持行人彻底离开画面数分钟再重入后的**原 `Person ID` 找回**、新行人 ID 动态扩展、**同帧活跃 ID 严格互斥**（绝不出现同帧同号）、**EMA 外观特征平滑更新**以及 `.npz` 跨会话持久化。
- **GPU 显存内零往返切图**：触发 ReID 时直接通过 `torchvision.ops.roi_align` 在设备 Tensor 上一次性并发裁剪缩放所有候选框并送入内置轻量 `OSNet`（或自定义 TorchScript / ONNX 模型），消除 CPU `cv2.resize` 循环造成的 GPU 空闲气泡。
- **三级有界异步帧流水线 & 智能帧率控制**：`CaptureWorker`（实时流 `maxsize=2` 丢旧保新零积压 / 本地文件无损预取）→ `GPU Inference` → `SinkWorker`（异步渲染、单调时钟 `FramePacer` 原速控制、MP4 录制与 FFmpeg 低延迟推流）。
- **`uv` 现代工程管理 & 极简可迭代源码**：零 `FastReID` / 旧版 `YOLOv5` 冗余源码包袱，核心追踪与底库逻辑全部收拢在 `src/person_reid/` 下约 800 行清晰代码中，开箱即可二次开发。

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

> **权重自动准备说明**：首次运行时，Ultralytics 会自动下载指定的 YOLO 权重（默认 `yolo26n.pt`，也可指定 `yolo11s.pt` 等），内置 `OSNet` 会自动从作者 Kaiyang Zhou 的官方 HuggingFace 仓库下载 `MSMT17` 预训练行人重识别权重并缓存至 `./weights/`。

---

## 快速开始与使用指南

### 1. 本地视频文件处理（导出结果 MP4 + 持久化行人特征底库）
离线导出时自动关闭人为帧率限速以跑满硬件最高吞吐，同时生成的 MP4 严格保持源视频原生播放帧率：

```bash
uv run realtime-detect-reid \
  --source ./demo.mp4 \
  --save-path ./outputs/result.mp4 \
  --gallery-path ./outputs/gallery.npz
```

### 2. 本地视频实时弹窗预览（自动按源视频 1.0x 原速节拍播放）

```bash
uv run realtime-detect-reid --source ./demo.mp4 --display
```

### 3. 本机 USB 摄像头 / RTSP 监控流实时识别（零积压低延迟模式）

```bash
# 本机默认摄像头
uv run realtime-detect-reid --source 0 --display

# RTSP 网络摄像头拉流
uv run realtime-detect-reid \
  --source "rtsp://admin:password@192.168.1.64:554/Streaming/Channels/1" \
  --display
```

### 4. RTSP 拉流识别 + FFmpeg 实时推流转发

```bash
uv run realtime-detect-reid \
  --source "rtsp://admin:password@192.168.1.64:554/Streaming/Channels/1" \
  --rtsp-push "rtsp://your-stream-server:554/live/person_reid" \
  --yolo-weights yolo26n.pt \
  --reid-arch osnet_x1_0
```

### 5. 使用自定义训练的 YOLO 或 ReID 权重（`.pth` / `.ts` / `.onnx`）

```bash
uv run realtime-detect-reid \
  --source ./demo.mp4 \
  --yolo-weights ./weights/custom_yolo.pt \
  --reid-weights ./weights/custom_reid.onnx \
  --save-path ./outputs/custom_out.mp4
```

> **TorchScript 兼容性说明**：PyTorch `2.16` 起已移除 `torch.jit`，`.ts` / `.jit.pt` 权重仅能在 PyTorch `< 2.16` 下加载。在 PyTorch `>= 2.16`（本项目当前锁定的版本）上请使用 `.pth` 或 `.onnx`，ONNX 需导出为动态 batch（输入 `(batch, 3, 256, 128)`）。
### 常用命令行参数一览

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--source` | `"0"` | 输入源：本地视频路径、摄像头编号（`0`）或 `rtsp://` / `rtmp://` 地址 |
| `--device` | `"auto"` | 推理设备：`auto`（自动优先 `cuda:0` → `mps` → `cpu`） |
| `--display` | `False` | 开启实时可视化窗口（按 `q` 退出） |
| `--save-path` | `None` | 保存渲染后的结果视频路径（如 `outputs/out.mp4`） |
| `--rtsp-push` | `None` | 通过 FFmpeg 编码推送至目标 RTSP / RTMP 服务器地址 |
| `--pace` | `"auto"` | 帧率节拍控制：`auto`（预览/推流本地文件时自动原速控帧）、`on`、`off` |
| `--yolo-weights` | `"yolo26n.pt"` | Ultralytics YOLO 模型名称或权重路径（如 `yolo26n.pt`、`yolo11s.pt`） |
| `--high-thresh` | `0.50` | 第一阶段主关联与新轨迹创建置信度阈值（低分恢复阈值由 `--conf-thres` 控制） |
| `--n-init` | `3` | 新轨迹连续命中多少帧后正式确认并触发首次 ReID 检索 |
| `--max-age` | `30` | 遮挡失配多少帧后销毁本地运动轨迹（全局底库中的 `Person ID` 永久保留） |
| `--reid-arch` | `"osnet_x1_0"` | 内置轻量 ReID 架构：`osnet_x0_25`、`osnet_x0_5`、`osnet_x0_75`、`osnet_x1_0` |
| `--reid-weights` | `None` | 自定义 ReID 模型权重路径（支持 `.pth`、TorchScript `.ts`、`.onnx`） |
| `--max-cosine-dist` | `0.32` | 底库余弦距离匹配阈值（越小越严格；小于等于阈值视为同一人，否则注册新 ID） |
| `--gallery-path` | `None` | 行人特征底库 `.npz` 文件路径（启动自动加载，退出自动保存） |

---

## 核心算法流程

与“每帧全量提取外观特征”的常规多目标追踪（MOT）不同，本框架将**高频帧间几何连续性**与**低频跨时空身份重识别**彻底解耦：

```mermaid
flowchart TD
    A["输入视频帧"] --> B["YOLO 行人检测 (class=0)<br/>过滤极小噪点框 & 计算边缘边距"]
    B --> C["两阶段纯几何运动关联 (ByteTrack + Kalman)<br/>1. 高分框匹配活跃/刚失配轨迹<br/>2. 低分遮挡框恢复失配轨迹"]
    C --> D{"是否需要触发 ReID？<br/>(新轨迹满 n_init 确认 / 长遮挡重连)"}
    D -- "否 (95%+ 常规帧)" --> E["直接沿用轨迹已绑定的 Global Person ID<br/>(0 次 ReID 推理开销)"]
    D -- "是 (<5% 关键事件)" --> F["GPU Tensor 显存内 roi_align 批量切图<br/>+ OSNet 提取 512-D 归一化特征"]
    F --> G["PersonGallery 余弦距离检索<br/>(自动屏蔽当前帧在场的其他活跃 ID)"]
    G --> H{"最小余弦距离 ≤ 阈值？"}
    H -- "命中历史人物" --> I["找回原 Global Person ID<br/>并做 EMA 特征平滑更新"]
    H -- "未命中 (新人物)" --> J["动态分配新 Global Person ID<br/>写入特征底库"]
    E & I & J --> K["输出带全局一致身份的追踪框"]
```

---

## 实现架构

关于**三级有界异步帧流水线（Capture / GPU Inference / Sink）**、**消除 CPU↔GPU 乒乓空闲气泡的显存切图设计**、**实时流丢旧保新 vs 本地视频单调时钟控速（Frame Pacer）**以及**二次开发指南**，请阅读独立架构文档：

- 📐 **[实现架构设计详解 (`docs/architecture.md`)](./docs/architecture.md)**

---

## 前沿相关框架对比

下表对比了当前主流开源行人追踪 / 重识别方案与本项目的核心架构差异：

| 框架 / 项目 | 架构类型 | ReID 触发频率 | 跨离场长时身份底库 (`Gallery`) | 与本项目的核心差异 |
| :--- | :--- | :--- | :--- | :--- |
| **本项目 (`realtime-detect-reid`)** | **YOLO + 两阶段几何追踪 + 事件懒触发 ReID + 动态底库** | **事件按需触发**<br>（跳过 95%+ 帧） | **原生支持**<br>（离开画面数分钟重入找回原 ID + 同帧互斥 + 持久化） | 专为**实时视频流持续扩展与找回全局行人身份**设计，兼顾纯运动追踪的高帧率与 ReID 检索的全局一致性，核心代码极简易改。 |
| **[BoxMOT](https://github.com/mikel-brostrom/boxmot)** | 插件化 Detector + ReID Encoder + Tracker（BoT-SORT / BoostTrack / StrongSORT） | **每帧全量提取**<br>（所有检测框每帧过 ReID） | 不内置长时开放集 Gallery（超过 `max_age` 后 ID 永久失效） | BoxMOT 侧重标准 MOT 榜单抗短时遮挡，每帧对全部框提特征开销较大，且人走出画面再回来会分配新 ID。 |
| **[Ultralytics Native Track](https://github.com/ultralytics/ultralytics)** | 单库一体化 `model.track()`（内置 ByteTrack / BoT-SORT） | ByteTrack 无 ReID；BoT-SORT 开启 `with_reid` 后**每帧提取** | 不支持 | API 最简，适合只看短时轨迹号的快速调用；但缺乏开放集特征底库检索、同帧全局 ID 互斥与自定义触发状态机。 |
| **[Roboflow Trackers](https://github.com/roboflow/trackers) + [re-ID](https://github.com/roboflow/re-ID) + [Supervision](https://github.com/roboflow/supervision)** | 检测器无关的现代组合式视觉管道（Apache-2.0） | 开启外观融合时**每帧提取** | 不内置动态开放集身份库 | 组件解耦清晰、区域越线/统计可视化丰富；同样聚焦帧间关联而非“按需检索 + 动态扩展全局行人库”。 |
| **[SeqNet](https://github.com/serend1p1ty/SeqNet) / [PSTR](https://github.com/JialeCao001/PSTR) / [FairMOT](https://github.com/ifzhang/FairMOT)** | **端到端联合网络**<br>（单骨干一次前向同时输出框与稠密 ReID 特征） | **每帧强制全图计算** | SeqNet/PSTR 面向静态图库搜索；FairMOT 仅短时追踪 | 端到端模型无法跳过常规帧的 ReID 分支计算，且往往强耦合特定骨干/旧版自定义算子，检测泛化精度与迭代灵活性不如现代 YOLO + 按需轻量 OSNet。 |
| **[NVIDIA DeepStream](https://github.com/NVIDIA-AI-IOT/deepstream_python_apps)** | C++/CUDA GStreamer 硬件编解码零拷贝流水线（`NvDCF` + TensorRT ReID） | 追踪器内部每帧或周期提取 | 需额外对接外部 MTMC 微服务 | 多路（8~64 路）RTSP 工业部署吞吐天花板，但强绑定 NVIDIA 硬件与 GStreamer 生态，二次开发门槛高。 |

---

## 依赖与参考开源仓库

本项目的工程实现建立在以下优秀开源项目与算法思想之上，谨致谢意：

- **[ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)**：提供高性能现代实时目标检测推理引擎（YOLO11 / YOLO26）。
- **[KaiyangZhou/deep-realtime-detect-reid (Torchreid)](https://github.com/KaiyangZhou/deep-realtime-detect-reid)** & **[kaiyangzhou/osnet (HuggingFace)](https://huggingface.co/kaiyangzhou/osnet)**：本项目裁剪并入的轻量级全尺度行人重识别骨干 `OSNet` 网络结构与 `MSMT17` 预训练权重来源。
- **[ifzhang/ByteTrack](https://github.com/ifzhang/ByteTrack)**：本项目运动追踪器采用的高低置信度两阶段 IoU 关联机制来源。
- **[nwojke/deep_sort](https://github.com/nwojke/deep_sort)** & **[ZQPei/deep_sort_pytorch](https://github.com/ZQPei/deep_sort_pytorch)**：8 维边界框空间卡尔曼滤波状态估计与轨迹生命周期（`Tentative` / `Confirmed`）设计参考。
- **[JDAI-CV/fast-reid](https://github.com/JDAI-CV/fast-reid)**：早期版本曾使用的通用重识别训练工具箱（重构后推理端已解耦移除，仍支持导入其导出的 ONNX / TorchScript 权重）。
- **[mikel-brostrom/boxmot](https://github.com/mikel-brostrom/boxmot)**：模块化多目标追踪生态参考。

---

## 相关学术论文引用

如果在研究或工程报告中参考了本框架涉及的核心算法，请引用以下相关文献：

1. **SORT** — Bewley, A., Ge, Z., Ott, L., Ramos, F., & Upcroft, B. (2016). *Simple online and realtime tracking*. IEEE International Conference on Image Processing (ICIP). https://arxiv.org/abs/1602.00763
2. **DeepSORT** — Wojke, N., Bewley, A., & Paulus, D. (2017). *Simple online and realtime tracking with a deep association metric*. IEEE International Conference on Image Processing (ICIP). https://arxiv.org/abs/1703.07402
3. **ByteTrack** — Zhang, Y., Sun, P., Jiang, Y., Yu, D., Weng, F., Yuan, Z., Luo, P., Liu, W., & Wang, X. (2022). *ByteTrack: Multi-object tracking by associating every detection box*. European Conference on Computer Vision (ECCV). https://arxiv.org/abs/2110.06864
4. **OSNet** — Zhou, K., Yang, Y., Cavallaro, A., & Xiang, T. (2019). *Omni-scale feature learning for person re-identification*. IEEE/CVF International Conference on Computer Vision (ICCV). https://arxiv.org/abs/1905.00953
5. **BoT-SORT** — Aharon, N., Orfaig, R., & Bobrovsky, B.-Z. (2022). *BoT-SORT: Robust associations multi-pedestrian tracking*. arXiv preprint. https://arxiv.org/abs/2206.14651
6. **FastReID** — He, L., Liao, X., Liu, W., Liu, X., Cheng, P., & Mei, T. (2023). *FastReID: A PyTorch toolbox for general instance re-identification*. ACM International Conference on Multimedia (ACM MM). https://arxiv.org/abs/2006.02631
7. **SeqNet (End-to-End Person Search)** — Li, Z., & Miao, D. (2021). *Sequential end-to-end network for efficient person search*. AAAI Conference on Artificial Intelligence. https://arxiv.org/abs/2012.13878
8. **FairMOT (Joint Detection & Tracking)** — Zhang, Y., Wang, C., Wang, X., Zeng, W., & Liu, W. (2021). *FairMOT: On the fairness of detection and re-identification in multiple object tracking*. International Journal of Computer Vision (IJCV). https://arxiv.org/abs/2004.01888

```bibtex
@inproceedings{wojke2017simple,
  title={Simple online and realtime tracking with a deep association metric},
  author={Wojke, Nicolai and Bewley, Alex and Paulus, Dietrich},
  booktitle={2017 IEEE International Conference on Image Processing (ICIP)},
  pages={3645--3649},
  year={2017}
}

@inproceedings{zhang2022bytetrack,
  title={ByteTrack: Multi-Object Tracking by Associating Every Detection Box},
  author={Zhang, Yifu and Sun, Peize and Jiang, Yi and Yu, Dongdong and Weng, Fucheng and Yuan, Zehuan and Luo, Ping and Liu, Wenyu and Wang, Xinggang},
  booktitle={European Conference on Computer Vision (ECCV)},
  pages={1--21},
  year={2022}
}

@inproceedings{zhou2019omni,
  title={Omni-Scale Feature Learning for Person Re-Identification},
  author={Zhou, Kaiyang and Yang, Yongxin and Cavallaro, Andrea and Xiang, Tao},
  booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  pages={3702--3712},
  year={2019}
}
```
