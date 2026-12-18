# SceneDetect 镜头切分与关键帧抽取（EntryPoint 模块）

视频镜头切分（shot/scene boundary detection）与按镜头抽取关键帧。
检测器：**PySceneDetect**（BSD-3-Clause，纯算法、无权重）+ 可选 **TransNetV2**（MIT，PyTorch 权重）。

> 本轮为**脚手架**：契约齐备、可被 daemon 发现；未下载权重、未启动 daemon、未做真机推理验证。

## 1. 能力

| 能力 | 路径 | 输入 | 输出 |
|---|---|---|---|
| `scene_detect` | `POST /predict/scene_detect` | 视频（multipart `file` / JSON `input_path`） | JSON 镜头列表；`output_format` 为 `rttm`/`edl` 时写文件产物 |
| `keyframes` | `POST /predict/keyframes` | 视频 + 可选镜头列表 | 关键帧图片（single / sequence / zip），响应恒为 `output_type = "file"` |

`scene_detect` 的 JSON 结果形状：

```json
{
  "video": {"path": "...", "fps": 25.0, "frame_count": 1200, "width": 1920, "height": 1080, "duration_seconds": 48.0},
  "detector": "content",
  "threshold": 27.0,
  "min_scene_len": 15,
  "scene_count": 2,
  "scenes": [
    {"index": 0, "start_time": 0.0, "end_time": 12.4, "start_frame": 0, "end_frame": 310,
     "duration": 12.4, "confidence": null, "detector": "content"}
  ]
}
```

`confidence` 仅 `transnetv2` 检测器给出（切点帧的预测概率），其余检测器为 `null`。

## 2. 依赖与安装

```bash
# 基础（daemon 按 module.toml 自动安装到 runtime/venvs/scenedetect/）
uv pip install -r requirements.txt

# 可选：TransNetV2 检测器（daemon 不消费，需手动安装）
pip install -r requirements-transnetv2.txt
```

| 依赖 | 用途 | 核实结论 |
|---|---|---|
| `scenedetect>=0.7.4,<0.8` | 镜头检测 + CLI | PyPI 包名 `scenedetect`，最新 0.7.4，`requires_python >=3.10`，SPDX `BSD-3-Clause`；依赖 click/numpy/**opencv-python**/platformdirs/tqdm（extras: `pyav`、`moviepy`） |
| `opencv-python`（随 scenedetect 安装） | 解码 + 抽帧写图 | 轮子自带 FFmpeg 解码库，**基础路径不需要系统 ffmpeg 二进制** |
| `transnetv2-pytorch>=1.0.5,<1.1` | 可选高精度检测器 | PyPI **无** `transnetv2` 包（404 已核）；`transnetv2-pytorch` 1.0.5 为第三方 PyTorch 重实现，SPDX `MIT`，依赖 ffmpeg-python/numpy/pandas/pillow/torch>=1.9.0/tqdm |
| `torch` | TransNetV2 推理 | 平台 `config/constraints.txt:41` 锁 `torch==2.11.0`；本模块为 CPU 后端，手动安装时请与该 pin 对齐 |

**跨平台注意**：基础路径纯 Python + OpenCV 轮子，Windows/Linux 一致。`transnetv2-pytorch` 会带入
`ffmpeg-python`（系统 ffmpeg 的薄封装）；本 adapter 自行用 OpenCV 解码喂帧，不调用它，
但该包 import 链是否强依赖系统 ffmpeg **未核实**（见 §7）。

## 3. 权重获取（仅 detector = transnetv2 需要）

`content` / `adaptive` / `threshold` 三个检测器**无权重**，开箱可用。TransNetV2 权重路径：

1. **平台下载（推荐）**：模块清单已声明 `[[models]] id = "transnetv2"`，
   `source = "huggingface"`、`repo_id = "Sn4kehead/TransNetV2"`、`target_dir = "transnetv2-v2"`，
   由 daemon 下载到 `models/transnetv2-v2/`。
2. **手动放置**：把 `transnetv2-pytorch-weights.pth` 放到 `models/transnetv2-v2/`（或 `EP_MODEL_DIR`）。
3. **环境变量覆盖**：`EP_TRANSNETV2_WEIGHTS=/abs/path/transnetv2-pytorch-weights.pth`。
4. **上游出处**：权威仓库 [soCzech/TransNetV2](https://github.com/soCzech/TransNetV2)（MIT），
   PyTorch 权重由仓库 `inference-pytorch/convert_weights.py` 从 TF SavedModel 转换而来；
   上游 `inference/transnetv2-weights` 为 git-lfs，需 `git lfs pull`。

本地缺失时 adapter **不联网下载**，返回 `503 MODEL_NOT_LOADED` 并指出期望路径。

## 4. 手动启动（MODULE_SPEC §9）

```powershell
$env:EP_HOST="127.0.0.1"; $env:EP_PORT="18002"
$env:EP_MODULE_ID="scenedetect"; $env:EP_BACKEND="cpu"; $env:EP_DEVICE="cpu"
$env:EP_MODELS_ROOT="F:\EntryPoint\models"
$env:EP_WORKSPACE="F:\EntryPoint\workspace"
python adapter.py
```

```bash
curl http://127.0.0.1:18002/health
curl http://127.0.0.1:18002/info
curl -X POST http://127.0.0.1:18002/predict/scene_detect \
  -F "file=@test.mp4" -F 'params={"detector":"content","min_scene_len":15}'
curl -X POST http://127.0.0.1:18002/predict/keyframes \
  -H "Content-Type: application/json" \
  -d '{"input_path":"/abs/test.mp4","params":{"strategy":"middle","output_mode":"zip"}}'
```

## 5. 参数说明

### scene_detect

| 参数 | 类型 | 默认 | 说明 |
|---|---|---|---|
| `detector` | select | `content` | `content` / `adaptive` / `threshold`（PySceneDetect）/ `transnetv2` |
| `min_scene_len` | integer | 15 | 最小镜头时长（帧），短于此的切点被合并 |
| `threshold` | float | 0.0 | 0 = 用检测器默认值（content 27 / adaptive 3 / threshold 12 / transnetv2 0.5） |
| `output_format` | select | `json` | `rttm` / `edl` 时按模块产物协议写文件（`output_path` 由执行器注入） |

### keyframes

| 参数 | 类型 | 默认 | 说明 |
|---|---|---|---|
| `scenes` | string(JSON) | `""` | `scene_detect` 的 `scenes` 数组；留空则现场检测 |
| `strategy` | select | `first` | 每镜首帧 / 中帧（`middle`）/ 均匀 N 帧（`even`） |
| `frames_per_scene` | integer | 1 | `strategy=even` 时每镜帧数 |
| `image_format` | select | `jpg` | `jpg` / `png` |
| `output_mode` | select | `zip` | `single`（恰好 1 帧）/ `sequence`（目录）/ `zip`（推荐） |
| `detector` / `min_scene_len` / `threshold` | — | — | 仅 `scenes` 留空时生效 |

## 6. 长任务、异步与取消边界

- 同步模式（默认）：阻塞至完成。
- 异步模式（可选扩展，ADAPTER_API §4.2）：JSON body 顶层 `"async": true` 或 `params.async = true`
  → `{"status":"accepted","task_id":...}`，随后 `GET /task/{task_id}` 轮询 `status/progress/message/result`。
  `/info` 声明 `"supports_async": true`。
- 取消/超时（§4.3）：客户端断开后 adapter **无法中断**已在执行的检测，推理自然收尾，
  期间该 worker 不可用；不额外回写响应（FastAPI 默认行为）。
- `/health` 只读探测缓存，不做重计算；scenedetect 或 OpenCV 不可用时返回 503。

## 7. 已知限制与未核实项（TODO）

- **已实测（2026-12-13）**：6 s / 150 帧 / 640×360 三硬切视频 → `scene_detect` 精确检出
  3 镜头（0–2 s / 2–4 s / 4–6 s，耗时 0.076 s）、`keyframes` 输出 3 张首帧 zip（0.117 s）；
  adapter 进程工作集 ≈80 MB（`ram_estimate_mb` 已回填为 256）。未测：transnetv2 检测器
  （需 torch + transnetv2-pytorch，本轮未装）、长视频与 4K 输入。
- `end_frame` 的开/闭区间语义直接透传检测器输出，未与 PySceneDetect 0.7.4 实测对齐；
  `keyframes` 按 `end_frame - 1` 取末帧。
- TransNetV2 的**滑窗策略（100 帧窗 / 25 重叠）为本 adapter 自行实现**，未与上游
  `inference` 脚本逐帧对齐；上游 README 只核实了 `TransNetV2()` 前向签名
  （输入 `[1, 100, 27, 48, 3]` uint8 RGB，输出 `single_frame_pred, all_frame_pred`）。
- `transnetv2-pytorch` wheel 约 32.7 MB，**疑**内置权重（上游 .pth 约 30.5 MB），未解压核实。
- HF 镜像 `Sn4kehead/TransNetV2` 的 `transnetv2-pytorch-weights.pth` 可达性已核（HTTP 200），
  但该仓库其余文件与卡片许可标注未逐项检视；上游权威许可为 MIT。
- `output_mode = "sequence"` 返回**目录路径**作为 `result`；平台执行器是否接受目录型文件产物未核实，
  管线内建议用 `zip`。
- `GET /task/{task_id}` 的 `TASK_NOT_FOUND` 错误码为扩展（ADAPTER_API §3 未定义）。
- 任务表在进程内存中，不落盘、不回收；进程重启后任务 ID 失效。
- OpenCV `CAP_PROP_POS_FRAMES` 定位在部分容器/编码下不精确，抽帧可能偏移若干帧。

## 8. 许可

- 模块主体（`adapter.py` 等）：随上游 PySceneDetect，**BSD-3-Clause** → `LICENSE`
  （`module.toml [module].license = "BSD-3-Clause"`）。
- 可选依赖 TransNetV2 及其权重：**MIT** → `LICENSE-TransNetV2`。
- 权重不入库：`module.toml [[models]]` 只声明下载源，`.gitignore` 覆盖 `transnetv2-v2/` 及常见权重后缀。

## 9. 目录

```
modules/scenedetect/
├── module.toml                  # 清单（category = video，backends = [cpu]）
├── adapter.py                   # 三端点 + 两个能力 + 异步任务
├── requirements.txt             # 基础依赖（daemon 消费）
├── requirements-transnetv2.txt  # 可选依赖（手动安装）
├── README.md
├── LICENSE                      # BSD-3-Clause（PySceneDetect 上游原文）
├── LICENSE-TransNetV2           # MIT（soCzech/TransNetV2 上游原文）
└── .gitignore                   # venv / 缓存 / 全部 target_dir 权重目录
```

反向同步为独立 repo 时由 `scripts/sync-model-repos.sh` 处理；本目录内**不执行** git 操作。

## 模型下载源（2026-12-13 ModelScope 核实）

- `transnetv2`：ModelScope 无同款 PyTorch 权重——候选仓 `zecongchen/transnetv2-weights` 为 TF
  SavedModel、`longit/transnetv2` 与 `q502892879/transnetv2-onnx` 为 ONNX，均非 HF
  `Sn4kehead/TransNetV2` 的 `transnetv2-pytorch-weights.pth`（30,508,183 B，sha256=834b10f2…）
  → **保留 HuggingFace 主源**，未声明 mirrors。
