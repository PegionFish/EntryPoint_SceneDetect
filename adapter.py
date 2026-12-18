"""
SceneDetect 镜头切分与关键帧抽取 — EntryPoint adapter

能力
----
POST /predict/scene_detect  视频 → JSON 镜头列表（或 rttm / edl 文件产物）
POST /predict/keyframes     视频 → 关键帧图片（single / sequence / zip，恒 output_type=file）

检测器
------
content / adaptive / threshold : PySceneDetect（BSD-3-Clause，纯算法，无权重）
transnetv2                    : TransNetV2（MIT，PyTorch 权重，可选）

契约依据：docs/ADAPTER_API.md §1-§5、docs/MODULE_SPEC.md §4/§5。
重依赖（scenedetect / cv2 / torch）全部惰性导入，/health 与 /info 不做重计算。
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
import threading
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import uvicorn
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse

# ---------------------------------------------------------------------------
# 环境变量（MODULE_SPEC §4）
# ---------------------------------------------------------------------------
EP_HOST = os.getenv("EP_HOST", "127.0.0.1")
EP_PORT = int(os.getenv("EP_PORT", "8902"))
EP_MODEL_DIR = os.getenv("EP_MODEL_DIR", "")
EP_MODELS_ROOT = os.getenv("EP_MODELS_ROOT", "")
EP_MODEL_ID = os.getenv("EP_MODEL_ID", "")
EP_DEVICE = os.getenv("EP_DEVICE", "cpu")
EP_BACKEND = os.getenv("EP_BACKEND", "cpu")
EP_DEVICE_INDEX = os.getenv("EP_DEVICE_INDEX", "")
EP_WORKSPACE = os.getenv("EP_WORKSPACE", "")
EP_MODULE_ID = os.getenv("EP_MODULE_ID", "scenedetect")
EP_LOG_LEVEL = os.getenv("EP_LOG_LEVEL", "INFO")

logging.basicConfig(
    level=getattr(logging, EP_LOG_LEVEL.upper(), logging.INFO),
    format=f"[{EP_MODULE_ID}] %(asctime)s %(levelname)s %(message)s",
)
log = logging.getLogger(EP_MODULE_ID)

MODULE_VERSION = "0.1.0"
# 与 module.toml [[models]].target_dir 保持一致
TRANSNET_TARGET_DIR = "transnetv2-v2"
TRANSNET_WEIGHTS_NAME = "transnetv2-pytorch-weights.pth"
# 单模型模块：capability 可服务的 model id（module.toml models[].id）。
# 权重由 detector="transnetv2" 选择；params.model 仅做请求级校验，
# 缺省 / null / 空串保持现有行为（不改变 detector 选择）。
SUPPORTED_MODEL_IDS: Tuple[str, ...] = ("transnetv2",)
DETECTOR_DEFAULTS = {
    "content": 27.0,
    "adaptive": 3.0,
    "threshold": 12.0,
    "transnetv2": 0.5,
}
DETECTORS = ("content", "adaptive", "threshold", "transnetv2")

CAPABILITIES = [
    {
        "name": "scene_detect",
        "input_type": "video",
        "output_type": "json",
        "params": {
            "detector": {"type": "select", "options": list(DETECTORS), "default": "content"},
            "min_scene_len": {"type": "integer", "default": 15, "min": 1, "max": 100000},
            "threshold": {"type": "float", "default": 0.0, "min": 0.0, "max": 255.0},
            "output_format": {"type": "select", "options": ["json", "rttm", "edl"], "default": "json"},
        },
    },
    {
        "name": "keyframes",
        "input_type": "video",
        "output_type": "image",
        "params": {
            "scenes": {"type": "string", "default": ""},
            "strategy": {"type": "select", "options": ["first", "middle", "even"], "default": "first"},
            "frames_per_scene": {"type": "integer", "default": 1, "min": 1, "max": 64},
            "image_format": {"type": "select", "options": ["jpg", "png"], "default": "jpg"},
            "output_mode": {"type": "select", "options": ["single", "sequence", "zip"], "default": "zip"},
            "detector": {"type": "select", "options": list(DETECTORS), "default": "content"},
            "min_scene_len": {"type": "integer", "default": 15, "min": 1, "max": 100000},
            "threshold": {"type": "float", "default": 0.0, "min": 0.0, "max": 255.0},
        },
    },
]

ProgressFn = Callable[[float, str], None]
# 行分隔符常量：避免在源码里写转义换行
NL = chr(10)


class AdapterError(Exception):
    """携带 ADAPTER_API §3 错误码的受控异常。"""

    def __init__(self, status_code: int, error_code: str, message: str, detail: Optional[str] = None):
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code
        self.message = message
        self.detail = detail


def _error(status_code: int, error_code: str, message: str, detail: Optional[str] = None) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "status": "error",
            "error_code": error_code,
            "message": message,
            "detail": detail,
        },
    )


def _noop_progress(_fraction: float, _message: str = "") -> None:
    return None


# ---------------------------------------------------------------------------
# 参数解析
# ---------------------------------------------------------------------------
def _parse_params(raw: Any) -> Dict[str, Any]:
    if raw is None:
        return {}
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return {}
        params = parsed if isinstance(parsed, dict) else {}
    else:
        params = raw if isinstance(raw, dict) else {}
    _validate_model_param(params)
    return params


def _validate_model_param(params: Dict[str, Any]) -> Optional[str]:
    """请求级 params.model 校验：单模型只接受自身 id；空值 → None（未指定）。"""
    raw = params.get("model")
    if raw is None:
        return None
    if isinstance(raw, str):
        value = raw.strip()
        if not value:
            return None
    else:
        value = str(raw).strip()
    if value not in SUPPORTED_MODEL_IDS:
        raise AdapterError(
            422,
            "INVALID_PARAMS",
            f"参数 model 取值非法: {raw!r}；本模块单模型可选: {', '.join(SUPPORTED_MODEL_IDS)}",
        )
    return value


def _int_param(params: Dict[str, Any], key: str, default: int, lo: int, hi: int) -> int:
    raw = params.get(key, default)
    try:
        value = int(float(raw))
    except (TypeError, ValueError):
        raise AdapterError(422, "INVALID_PARAMS", f"参数 {key} 需要整数，得到: {raw!r}")
    if not (lo <= value <= hi):
        raise AdapterError(422, "INVALID_PARAMS", f"参数 {key} 需在 [{lo}, {hi}] 内，得到: {value}")
    return value


def _float_param(params: Dict[str, Any], key: str, default: float, lo: float, hi: float) -> float:
    raw = params.get(key, default)
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise AdapterError(422, "INVALID_PARAMS", f"参数 {key} 需要数值，得到: {raw!r}")
    if not (lo <= value <= hi):
        raise AdapterError(422, "INVALID_PARAMS", f"参数 {key} 需在 [{lo}, {hi}] 内，得到: {value}")
    return value


def _choice_param(params: Dict[str, Any], key: str, default: str, options: Tuple[str, ...]) -> str:
    value = str(params.get(key) or default).strip().lower()
    if value not in options:
        raise AdapterError(
            422,
            "INVALID_PARAMS",
            f"参数 {key} 取值非法: {value!r}",
            "可选: " + ", ".join(options),
        )
    return value


def _resolve_threshold(params: Dict[str, Any], detector: str) -> float:
    """threshold=0（或缺省）表示采用检测器默认值。"""
    raw = _float_param(params, "threshold", 0.0, 0.0, 255.0)
    return raw if raw > 0 else DETECTOR_DEFAULTS[detector]


# ---------------------------------------------------------------------------
# 后端探测（惰性，缓存）
# ---------------------------------------------------------------------------
_probe_cache: Dict[str, Any] = {}
_probe_lock = threading.Lock()


def _resolve_transnet_weights() -> Optional[Path]:
    """按 EP_TRANSNETV2_WEIGHTS → EP_MODEL_DIR → EP_MODELS_ROOT/<target_dir> → 包内置 顺序查找权重。"""
    candidates: List[Path] = []
    override = os.getenv("EP_TRANSNETV2_WEIGHTS", "").strip()
    if override:
        candidates.append(Path(override))
    bases: List[Path] = []
    if EP_MODEL_DIR:
        bases.append(Path(EP_MODEL_DIR))
    if EP_MODELS_ROOT:
        bases.append(Path(EP_MODELS_ROOT) / TRANSNET_TARGET_DIR)
    for base in bases:
        candidates.append(base / TRANSNET_WEIGHTS_NAME)
        candidates.append(base / "transnetv2" / TRANSNET_WEIGHTS_NAME)
    try:
        import transnetv2_pytorch  # noqa: WPS433

        pkg_dir = Path(getattr(transnetv2_pytorch, "__file__", "")).parent
        if pkg_dir.is_dir():
            candidates.extend(sorted(pkg_dir.rglob(TRANSNET_WEIGHTS_NAME)))
    except Exception:
        pass
    for candidate in candidates:
        try:
            if candidate.is_file():
                return candidate
        except OSError:
            continue
    return None


def _probe_backends() -> Dict[str, Any]:
    with _probe_lock:
        if _probe_cache:
            return dict(_probe_cache)
        info: Dict[str, Any] = {}
        try:
            import scenedetect

            info["scenedetect"] = {
                "available": True,
                "version": getattr(scenedetect, "__version__", "unknown"),
            }
        except Exception as exc:
            info["scenedetect"] = {"available": False, "error": str(exc)}
        try:
            import cv2

            info["opencv"] = {"available": True, "version": getattr(cv2, "__version__", "unknown")}
        except Exception as exc:
            info["opencv"] = {"available": False, "error": str(exc)}
        try:
            import torch
            from transnetv2_pytorch import TransNetV2  # noqa: F401

            weights = _resolve_transnet_weights()
            info["transnetv2"] = {
                "available": True,
                "torch": getattr(torch, "__version__", "unknown"),
                "weights": str(weights) if weights else None,
            }
        except Exception as exc:
            info["transnetv2"] = {"available": False, "error": str(exc)}
        _probe_cache.update(info)
        return dict(_probe_cache)


# ---------------------------------------------------------------------------
# 视频元信息与场景构造
# ---------------------------------------------------------------------------
def _video_meta(path: Path) -> Dict[str, Any]:
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise AdapterError(400, "INVALID_INPUT", f"无法打开视频文件: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    duration = round(frame_count / fps, 3) if fps > 0 and frame_count > 0 else None
    return {
        "path": str(path),
        "fps": round(fps, 6) if fps > 0 else None,
        "frame_count": frame_count or None,
        "width": width or None,
        "height": height or None,
        "duration_seconds": duration,
    }


def _tc_value(timecode: Any, attr: str) -> Optional[float]:
    fn = getattr(timecode, attr, None)
    if callable(fn):
        try:
            return fn()
        except Exception:
            return None
    return None


def _scene_bounds(scene: Any) -> Tuple[Any, Any]:
    start = getattr(scene, "start", None)
    if start is None:
        start = getattr(scene, "start_timecode", None)
    end = getattr(scene, "end", None)
    if end is None:
        end = getattr(scene, "end_timecode", None)
    if start is None or end is None:
        try:
            start, end = scene
        except Exception:
            raise AdapterError(
                500,
                "INTERNAL_ERROR",
                "无法解析 PySceneDetect 场景对象",
                repr(scene)[:200],
            )
    return start, end


def _scene_dict(
    index: int,
    start_frame: int,
    end_frame: int,
    fps: Optional[float],
    detector: str,
    confidence: Optional[float] = None,
    start_time: Optional[float] = None,
    end_time: Optional[float] = None,
) -> Dict[str, Any]:
    if start_time is None and fps:
        start_time = start_frame / fps
    if end_time is None and fps:
        end_time = end_frame / fps
    duration = None
    if start_time is not None and end_time is not None:
        duration = round(end_time - start_time, 3)
    return {
        "index": index,
        "start_time": round(start_time, 3) if start_time is not None else None,
        "end_time": round(end_time, 3) if end_time is not None else None,
        "start_frame": int(start_frame),
        "end_frame": int(end_frame),
        "duration": duration,
        "confidence": round(confidence, 4) if confidence is not None else None,
        "detector": detector,
    }


# ---------------------------------------------------------------------------
# 检测：PySceneDetect
# ---------------------------------------------------------------------------
def _detect_scenedetect(
    src: Path,
    detector: str,
    threshold: float,
    min_scene_len: int,
    fps: Optional[float],
    progress: ProgressFn,
) -> List[Dict[str, Any]]:
    try:
        from scenedetect import detect as sd_detect
        from scenedetect.detectors import AdaptiveDetector, ContentDetector, ThresholdDetector
    except Exception as exc:
        raise AdapterError(503, "MODEL_NOT_LOADED", "PySceneDetect 不可用", str(exc))

    if detector == "content":
        sd_detector = ContentDetector(threshold=threshold, min_scene_len=min_scene_len)
    elif detector == "adaptive":
        sd_detector = AdaptiveDetector(adaptive_threshold=threshold, min_scene_len=min_scene_len)
    else:
        sd_detector = ThresholdDetector(threshold=threshold, min_scene_len=min_scene_len)

    progress(0.0, f"PySceneDetect 检测中（{detector}）")
    try:
        scene_list = sd_detect(str(src), sd_detector, show_progress=False)
    except AdapterError:
        raise
    except Exception as exc:
        raise AdapterError(500, "INFERENCE_ERROR", f"PySceneDetect 检测失败: {exc}")

    scenes: List[Dict[str, Any]] = []
    for index, scene in enumerate(scene_list):
        start_tc, end_tc = _scene_bounds(scene)
        start_frame = _tc_value(start_tc, "get_frames")
        end_frame = _tc_value(end_tc, "get_frames")
        if start_frame is None or end_frame is None:
            raise AdapterError(
                500,
                "INTERNAL_ERROR",
                "场景边界缺少帧号（FrameTimecode.get_frames 不可用）",
                f"scene={index} type={type(scene)!r}",
            )
        scenes.append(
            _scene_dict(
                index,
                int(start_frame),
                int(end_frame),
                fps,
                detector,
                start_time=_tc_value(start_tc, "get_seconds"),
                end_time=_tc_value(end_tc, "get_seconds"),
            )
        )
    progress(1.0, f"检测完成，共 {len(scenes)} 个镜头")
    return scenes


# ---------------------------------------------------------------------------
# 检测：TransNetV2（可选）
# ---------------------------------------------------------------------------
def _detect_transnet(
    src: Path,
    threshold: float,
    min_scene_len: int,
    fps: Optional[float],
    progress: ProgressFn,
) -> List[Dict[str, Any]]:
    try:
        import cv2
        import numpy as np
        import torch
        from transnetv2_pytorch import TransNetV2
    except Exception as exc:
        raise AdapterError(
            503,
            "MODEL_NOT_LOADED",
            "TransNetV2 依赖不可用（需 pip install -r requirements-transnetv2.txt）",
            str(exc),
        )

    weights = _resolve_transnet_weights()
    if weights is None:
        expected = (
            Path(EP_MODELS_ROOT) / TRANSNET_TARGET_DIR / TRANSNET_WEIGHTS_NAME
            if EP_MODELS_ROOT
            else Path("<EP_MODELS_ROOT>") / TRANSNET_TARGET_DIR / TRANSNET_WEIGHTS_NAME
        )
        raise AdapterError(
            503,
            "MODEL_NOT_LOADED",
            "TransNetV2 权重缺失",
            f"期望文件: {expected}；经平台模型管理器下载，或设 EP_TRANSNETV2_WEIGHTS 指向已有 .pth",
        )

    try:
        model = TransNetV2()
        state = torch.load(str(weights), map_location="cpu")
        model.load_state_dict(state)
        model.eval()
    except Exception as exc:
        raise AdapterError(503, "MODEL_NOT_LOADED", f"TransNetV2 权重加载失败: {exc}", str(weights))

    window, overlap = 100, 25
    stride = window - overlap
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        cap.release()
        raise AdapterError(400, "INVALID_INPUT", f"无法打开视频文件: {src}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    pending: List[Any] = []
    preds: List[float] = []
    read_frames = 0

    def run_window(frames: List[Any]) -> List[float]:
        arr = np.stack(frames)[None, ...]
        with torch.no_grad():
            single_frame_pred, _all_frame_pred = model(torch.from_numpy(arr))
            probs = torch.sigmoid(single_frame_pred).cpu().numpy().reshape(-1)
        return [float(x) for x in probs]

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            small = cv2.resize(frame, (48, 27), interpolation=cv2.INTER_AREA)
            pending.append(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
            read_frames += 1
            if len(pending) >= window:
                probs = run_window(pending[:window])
                preds.extend(probs[:stride])
                pending = pending[stride:]
            if total > 0 and read_frames % 200 == 0:
                progress(min(0.95, read_frames / total), f"TransNetV2 推理中 {read_frames}/{total}")
        if pending:
            padded = pending + [pending[-1]] * (window - len(pending))
            probs = run_window(padded[:window])
            preds.extend(probs[: len(pending)])
    except AdapterError:
        raise
    except Exception as exc:
        raise AdapterError(500, "INFERENCE_ERROR", f"TransNetV2 推理失败: {exc}")
    finally:
        cap.release()

    if not preds:
        raise AdapterError(500, "INFERENCE_ERROR", "TransNetV2 未产出任何预测")

    # 逐帧概率 → 切点 → 合并过短镜头
    starts: List[int] = [0]
    for frame_index in range(1, len(preds)):
        if preds[frame_index] >= threshold and (frame_index - starts[-1]) >= min_scene_len:
            starts.append(frame_index)
    scenes: List[Dict[str, Any]] = []
    for index, start_frame in enumerate(starts):
        end_frame = starts[index + 1] if index + 1 < len(starts) else len(preds)
        confidence = preds[start_frame] if start_frame > 0 else None
        scenes.append(_scene_dict(index, start_frame, end_frame, fps, "transnetv2", confidence=confidence))
    progress(1.0, f"检测完成，共 {len(scenes)} 个镜头")
    return scenes


def _detect(
    src: Path,
    params: Dict[str, Any],
    progress: ProgressFn,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], str, float, int]:
    detector = _choice_param(params, "detector", "content", DETECTORS)
    min_scene_len = _int_param(params, "min_scene_len", 15, 1, 100000)
    threshold = _resolve_threshold(params, detector)
    meta = _video_meta(src)
    fps = meta.get("fps")
    if detector == "transnetv2":
        scenes = _detect_transnet(src, threshold, min_scene_len, fps, progress)
    else:
        scenes = _detect_scenedetect(src, detector, threshold, min_scene_len, fps, progress)
    return meta, scenes, detector, threshold, min_scene_len


# ---------------------------------------------------------------------------
# 文本产物（rttm-like / edl）
# ---------------------------------------------------------------------------
def _smpte(seconds: Optional[float], fps: Optional[float]) -> str:
    rate = int(round(fps)) if fps and fps > 0 else 25
    total_frames = int(round((seconds or 0.0) * rate))
    frame = total_frames % rate
    total_seconds = total_frames // rate
    return (
        f"{total_seconds // 3600:02d}:"
        f"{(total_seconds % 3600) // 60:02d}:"
        f"{total_seconds % 60:02d}:"
        f"{frame:02d}"
    )


def _to_rttm(result: Dict[str, Any]) -> str:
    stem = Path(result["video"]["path"]).stem or "video"
    lines: List[str] = []
    for scene in result["scenes"]:
        start = scene.get("start_time") or 0.0
        duration = scene.get("duration") or 0.0
        lines.append(
            f"SCENE {stem} 1 {start:.3f} {duration:.3f} <NA> <NA> "
            f"scene_{scene['index']} <NA> <NA>"
        )
    return NL.join(lines) + NL


def _to_edl(result: Dict[str, Any]) -> str:
    fps = result["video"].get("fps")
    stem = Path(result["video"]["path"]).stem or "video"
    lines: List[str] = [f"TITLE: {stem}", "FCM: NON-DROP FRAME", ""]
    for scene in result["scenes"]:
        start = _smpte(scene.get("start_time"), fps)
        end = _smpte(scene.get("end_time"), fps)
        lines.append(
            f"{scene['index'] + 1:03d}  AX       V     C        {start} {end} {start} {end}"
        )
    return NL.join(lines) + NL


# ---------------------------------------------------------------------------
# 输出路径
# ---------------------------------------------------------------------------
def _output_root() -> Path:
    root = Path(EP_WORKSPACE) if EP_WORKSPACE else Path(tempfile.gettempdir())
    root.mkdir(parents=True, exist_ok=True)
    return root


def _resolve_output_path(injected: Any, default_name: str) -> Path:
    if injected:
        path = Path(str(injected))
        path.parent.mkdir(parents=True, exist_ok=True)
        return path
    return _output_root() / default_name


# ---------------------------------------------------------------------------
# 关键帧
# ---------------------------------------------------------------------------
def _parse_scenes(raw: Any) -> Optional[List[Dict[str, Any]]]:
    if raw is None or raw == "":
        return None
    data = raw
    if isinstance(raw, str):
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            raise AdapterError(422, "INVALID_PARAMS", "参数 scenes 不是合法 JSON")
    if isinstance(data, dict):
        data = data.get("scenes")
    if not isinstance(data, list) or not data:
        raise AdapterError(422, "INVALID_PARAMS", "参数 scenes 需为非空镜头数组")
    scenes: List[Dict[str, Any]] = []
    for index, item in enumerate(data):
        if not isinstance(item, dict):
            raise AdapterError(422, "INVALID_PARAMS", f"scenes[{index}] 不是对象")
        try:
            start_frame = int(item["start_frame"])
            end_frame = int(item["end_frame"])
        except (KeyError, TypeError, ValueError):
            raise AdapterError(
                422,
                "INVALID_PARAMS",
                f"scenes[{index}] 缺少整数 start_frame / end_frame",
            )
        scenes.append(
            {
                "index": int(item.get("index", index)),
                "start_frame": start_frame,
                "end_frame": end_frame,
            }
        )
    return scenes


def _target_frames(scene: Dict[str, Any], strategy: str, frames_per_scene: int) -> List[int]:
    start = int(scene["start_frame"])
    end = int(scene["end_frame"])
    last = max(start, end - 1)
    if strategy == "first":
        return [start]
    if strategy == "middle":
        return [(start + last) // 2]
    span = last - start
    if frames_per_scene <= 1 or span <= 0:
        return [start]
    return [start + round(span * k / (frames_per_scene - 1)) for k in range(frames_per_scene)]


def _extract_frames(
    src: Path,
    scenes: List[Dict[str, Any]],
    strategy: str,
    frames_per_scene: int,
    image_format: str,
    out_dir: Path,
    progress: ProgressFn,
) -> List[Path]:
    import cv2

    targets: List[Tuple[int, int]] = []
    for scene in scenes:
        for frame_index in _target_frames(scene, strategy, frames_per_scene):
            targets.append((int(scene["index"]), int(frame_index)))
    if not targets:
        raise AdapterError(422, "INVALID_PARAMS", "未得到任何待抽帧位置")

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        cap.release()
        raise AdapterError(400, "INVALID_INPUT", f"无法打开视频文件: {src}")

    out_dir.mkdir(parents=True, exist_ok=True)
    files: List[Path] = []
    try:
        for position, (scene_index, frame_index) in enumerate(targets):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = cap.read()
            if not ok:
                log.warning("抽帧失败：scene=%s frame=%s", scene_index, frame_index)
                continue
            path = out_dir / f"scene_{scene_index:04d}_f{frame_index:08d}.{image_format}"
            write_params = [cv2.IMWRITE_JPEG_QUALITY, 92] if image_format == "jpg" else []
            if cv2.imwrite(str(path), frame, write_params):
                files.append(path)
            else:
                log.warning("写图失败：%s", path)
            progress((position + 1) / len(targets), f"抽帧 {position + 1}/{len(targets)}")
    finally:
        cap.release()
    return files


def _package_output(
    files: List[Path],
    output_mode: str,
    image_format: str,
    injected: Any,
) -> Tuple[Path, Dict[str, Any]]:
    if output_mode == "single":
        if len(files) != 1:
            raise AdapterError(
                422,
                "INVALID_PARAMS",
                f"output_mode=single 仅在恰好 1 帧时可用（当前 {len(files)} 帧）",
                "改用 output_mode=zip 或 sequence",
            )
        out_path = _resolve_output_path(injected, f"keyframe_{uuid.uuid4().hex[:8]}.{image_format}")
        shutil.copyfile(str(files[0]), str(out_path))
        return out_path, {"frame_count": 1, "output_mode": "single", "files": [out_path.name]}

    if output_mode == "sequence":
        out_dir = Path(str(injected)) if injected else _output_root() / f"keyframes_{uuid.uuid4().hex[:8]}"
        out_dir.mkdir(parents=True, exist_ok=True)
        names: List[str] = []
        for path in files:
            target = out_dir / path.name
            shutil.copyfile(str(path), str(target))
            names.append(target.name)
        return out_dir, {"frame_count": len(names), "output_mode": "sequence", "files": names}

    out_path = _resolve_output_path(injected, f"keyframes_{uuid.uuid4().hex[:8]}.zip")
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, arcname=path.name)
    return out_path, {
        "frame_count": len(files),
        "output_mode": "zip",
        "files": [path.name for path in files],
    }


# ---------------------------------------------------------------------------
# 能力实现
# ---------------------------------------------------------------------------
def _run_scene_detect(src: Path, params: Dict[str, Any], progress: ProgressFn) -> Dict[str, Any]:
    output_format = _choice_param(params, "output_format", "json", ("json", "rttm", "edl"))
    meta, scenes, detector, threshold, min_scene_len = _detect(src, params, progress)
    result = {
        "video": meta,
        "detector": detector,
        "threshold": threshold,
        "min_scene_len": min_scene_len,
        "scene_count": len(scenes),
        "scenes": scenes,
    }
    if output_format == "json":
        return {
            "status": "completed",
            "output_type": "json",
            "result": result,
            "output_path": None,
        }
    text = _to_rttm(result) if output_format == "rttm" else _to_edl(result)
    out_path = _resolve_output_path(
        params.get("output_path"),
        f"scene_detect_{uuid.uuid4().hex[:8]}.{output_format}",
    )
    out_path.write_text(text, encoding="utf-8")
    return {
        "status": "completed",
        "output_type": "file",
        "result": str(out_path),
        "output_path": str(out_path),
        "metadata": {"scene_count": len(scenes), "detector": detector, "format": output_format},
    }


def _run_keyframes(src: Path, params: Dict[str, Any], progress: ProgressFn) -> Dict[str, Any]:
    strategy = _choice_param(params, "strategy", "first", ("first", "middle", "even"))
    frames_per_scene = _int_param(params, "frames_per_scene", 1, 1, 64)
    image_format = _choice_param(params, "image_format", "jpg", ("jpg", "png"))
    output_mode = _choice_param(params, "output_mode", "zip", ("single", "sequence", "zip"))

    scenes = _parse_scenes(params.get("scenes"))
    detector = "provided"
    if scenes is None:
        _meta, detected, detector, _threshold, _min_len = _detect(src, params, progress)
        scenes = [
            {
                "index": int(scene["index"]),
                "start_frame": int(scene["start_frame"]),
                "end_frame": int(scene["end_frame"]),
            }
            for scene in detected
        ]

    staging = Path(tempfile.mkdtemp(prefix="scenedetect_frames_"))
    try:
        files = _extract_frames(
            src, scenes, strategy, frames_per_scene, image_format, staging, progress
        )
        if not files:
            raise AdapterError(500, "INFERENCE_ERROR", "未能抽取任何关键帧")
        out_path, metadata = _package_output(
            files, output_mode, image_format, params.get("output_path")
        )
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    metadata.update({"detector": detector, "strategy": strategy, "scene_count": len(scenes)})
    return {
        "status": "completed",
        "output_type": "file",
        "result": str(out_path),
        "output_path": str(out_path),
        "metadata": metadata,
    }


# ---------------------------------------------------------------------------
# 异步任务（ADAPTER_API §4.2，可选扩展）
# ---------------------------------------------------------------------------
_TASKS: Dict[str, Dict[str, Any]] = {}
_TASKS_LOCK = threading.Lock()


def _task_set(task_id: str, **fields: Any) -> None:
    with _TASKS_LOCK:
        _TASKS.setdefault(task_id, {}).update(fields)


def _start_task(job: Callable[[ProgressFn], Dict[str, Any]], cleanup: Optional[Callable[[], None]]) -> str:
    task_id = uuid.uuid4().hex
    _task_set(task_id, status="running", progress=0.0, message="started", result=None)

    def runner() -> None:
        try:
            payload = job(
                lambda fraction, message="": _task_set(
                    task_id,
                    progress=max(0.0, min(1.0, float(fraction))),
                    message=message,
                )
            )
            _task_set(task_id, status="completed", progress=1.0, message="completed", **payload)
        except AdapterError as exc:
            _task_set(
                task_id,
                status="error",
                error_code=exc.error_code,
                message=exc.message,
                detail=exc.detail,
            )
        except Exception as exc:  # pragma: no cover - 兜底
            log.exception("异步任务失败")
            _task_set(task_id, status="error", error_code="INTERNAL_ERROR", message=str(exc))
        finally:
            if cleanup is not None:
                cleanup()

    threading.Thread(target=runner, daemon=True).start()
    return task_id


# ---------------------------------------------------------------------------
# HTTP 层
# ---------------------------------------------------------------------------
app = FastAPI(title=f"EntryPoint Module: {EP_MODULE_ID}", version=MODULE_VERSION)


@app.on_event("startup")
async def _startup() -> None:
    backends = _probe_backends()
    log.info("后端探测: %s", json.dumps(backends, ensure_ascii=False))


@app.get("/health")
async def health():
    backends = _probe_backends()
    ready = backends.get("scenedetect", {}).get("available") and backends.get("opencv", {}).get(
        "available"
    )
    if not ready:
        return JSONResponse(
            status_code=503,
            content={"status": "not_ready", "backends": backends},
        )
    return {"status": "ok", "backends": backends}


@app.get("/info")
async def info():
    return {
        "module_id": EP_MODULE_ID,
        "name": "SceneDetect 镜头切分与关键帧",
        "version": MODULE_VERSION,
        "model_id": EP_MODEL_ID,
        "device": EP_DEVICE,
        "backend": EP_BACKEND,
        "supports_async": True,
        "capabilities": CAPABILITIES,
        "backends": _probe_backends(),
    }


@app.get("/task/{task_id}")
async def task_status(task_id: str):
    with _TASKS_LOCK:
        task = _TASKS.get(task_id)
    if task is None:
        return _error(404, "TASK_NOT_FOUND", f"未知任务: {task_id}")
    return {"task_id": task_id, **task}


async def _resolve_request(
    request: Request,
    file: Optional[UploadFile],
    input_path_form: Optional[str],
    params_form: Optional[str],
) -> Tuple[Dict[str, Any], Path, Optional[Path], bool]:
    """返回 (params, 输入路径, 临时目录, async 标志)。"""
    content_type = request.headers.get("content-type", "")
    tmp_dir: Optional[Path] = None
    if "application/json" in content_type:
        body = await request.json()
        if not isinstance(body, dict):
            raise AdapterError(400, "INVALID_INPUT", "JSON body 必须是对象")
        params = _parse_params(body.get("params"))
        async_flag = bool(body.get("async", False)) or bool(params.get("async", False))
        input_path = body.get("input_path")
        if not input_path:
            raise AdapterError(
                400,
                "INVALID_INPUT",
                "需要 JSON body 的 input_path 或 multipart 的 file",
            )
        src = Path(str(input_path))
        if not src.is_file():
            raise AdapterError(400, "FILE_NOT_FOUND", f"input_path 不存在: {input_path}")
        return params, src, tmp_dir, async_flag

    params = _parse_params(params_form)
    async_flag = bool(params.get("async", False))
    if file is not None and file.filename:
        suffix = Path(file.filename).suffix or ".mp4"
        tmp_dir = Path(tempfile.mkdtemp(prefix="scenedetect_upload_"))
        src = tmp_dir / f"upload_{uuid.uuid4().hex[:8]}{suffix}"
        src.write_bytes(await file.read())
    elif input_path_form:
        src = Path(input_path_form)
        if not src.is_file():
            raise AdapterError(400, "FILE_NOT_FOUND", f"input_path 不存在: {input_path_form}")
    else:
        raise AdapterError(400, "INVALID_INPUT", "请提供 file（multipart）或 input_path")
    return params, src, tmp_dir, async_flag


@app.post("/predict/{capability}")
async def predict(
    capability: str,
    request: Request,
    file: Optional[UploadFile] = File(None),
    input_path_form: Optional[str] = Form(None, alias="input_path"),
    params_form: Optional[str] = Form(None, alias="params"),
):
    if capability not in ("scene_detect", "keyframes"):
        return _error(404, "INVALID_CAPABILITY", f"Unknown capability: {capability}")

    tmp_dir: Optional[Path] = None
    try:
        params, src, tmp_dir, async_flag = await _resolve_request(
            request, file, input_path_form, params_form
        )

        def job(progress: ProgressFn) -> Dict[str, Any]:
            started = time.time()
            if capability == "scene_detect":
                payload = _run_scene_detect(src, params, progress)
            else:
                payload = _run_keyframes(src, params, progress)
            payload["elapsed_seconds"] = round(time.time() - started, 3)
            return payload

        if async_flag:
            cleanup = (
                (lambda: shutil.rmtree(tmp_dir, ignore_errors=True)) if tmp_dir is not None else None
            )
            task_id = _start_task(job, cleanup)
            tmp_dir = None  # 交由任务线程清理
            return {"status": "accepted", "task_id": task_id}

        return job(_noop_progress)
    except AdapterError as exc:
        return _error(exc.status_code, exc.error_code, exc.message, exc.detail)
    except Exception as exc:  # pragma: no cover - 兜底
        log.exception("处理失败")
        return _error(500, "INTERNAL_ERROR", f"未分类内部错误: {exc}")
    finally:
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    log.info("启动 %s 服务, 端口 %d", EP_MODULE_ID, EP_PORT)
    # 只绑回环（ADAPTER_API §1.2）：硬编码 0.0.0.0 会触发 Windows 防火墙弹窗
    uvicorn.run(app, host=EP_HOST, port=EP_PORT, log_level=EP_LOG_LEVEL.lower())
