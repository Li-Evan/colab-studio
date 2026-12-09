"""Stage 3a: Unified inference client (chat / image / video) with strict validation & atomic local storage."""

from __future__ import annotations

import asyncio
import base64
import binascii
import errno
import io
import json
import math
import os
import posixpath
import re
import stat
import struct
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from urllib.parse import unquote, urlparse

import httpx
from fastapi import HTTPException
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field, field_validator

from colab_studio.locking import append_jsonl_safe, atomic_write_bytes, atomic_write_text, file_lock, lock_path_for

MAX_SEED = 2**32 - 1
ALLOWED_REMOTE_HEALTH_STATUSES = frozenset({"loading", "ready", "error"})
_HISTORY_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SAFE_PNG_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,195}\.[Pp][Nn][Gg]$")


class ChatMessageInput(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str | list[dict[str, Any]]


class ChatRequest(BaseModel):
    messages: list[ChatMessageInput] = Field(..., min_length=1)
    conversation_id: str | None = Field(default=None, max_length=80)
    max_tokens: int = Field(default=1024, ge=1, le=8192)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, ge=0.05, le=1.0)
    seed: int | None = Field(default=None, ge=0, le=MAX_SEED)


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=4000)
    negative_prompt: str = Field(default="", max_length=2000)
    width: int = Field(default=1024, ge=512, le=1536)
    height: int = Field(default=1024, ge=512, le=1536)
    steps: int = Field(default=30, ge=1, le=60)
    guidance_scale: float = Field(default=4.0, ge=0.0, le=15.0)
    seed: int | None = Field(default=None, ge=0, le=MAX_SEED)

    @field_validator("prompt")
    @classmethod
    def prompt_not_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("提示词不能为空")
        return stripped

    @field_validator("width", "height")
    @classmethod
    def must_be_multiple_of_16(cls, value: int) -> int:
        if value % 16 != 0:
            raise ValueError("宽高必须是 16 的倍数")
        return value


class VideoGenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=4000)
    negative_prompt: str = Field(default="", max_length=2000)
    width: int = Field(default=832, ge=256, le=1280)
    height: int = Field(default=480, ge=256, le=1280)
    num_frames: int = Field(default=49, ge=9, le=161)
    fps: int = Field(default=16, ge=6, le=30)
    steps: int = Field(default=30, ge=1, le=80)
    guidance_scale: float = Field(default=5.0, ge=0.0, le=15.0)
    seed: int | None = Field(default=None, ge=0, le=MAX_SEED)

    @field_validator("prompt")
    @classmethod
    def prompt_not_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("提示词不能为空")
        return stripped

    @field_validator("width", "height")
    @classmethod
    def must_be_multiple_of_16(cls, value: int) -> int:
        if value % 16 != 0:
            raise ValueError("宽高必须是 16 的倍数")
        return value


def extract_error_detail(resp: httpx.Response) -> str:
    try:
        payload = resp.json()
        if isinstance(payload, dict) and payload.get("detail"):
            detail = payload["detail"]
            if isinstance(detail, list):
                parts = [
                    f"{(item.get('loc') or ['参数'])[-1]}: {item.get('msg', item)}"
                    if isinstance(item, dict)
                    else str(item)
                    for item in detail
                ]
                return "；".join(parts)
            return str(detail)
    except ValueError:
        pass
    text = resp.text.strip()
    return text[:400] if text else f"远端返回 HTTP {resp.status_code}"


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate_png_bytes(image_bytes: bytes) -> tuple[int, int]:
    """Decode and verify PNG integrity, returning actual (width, height)."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            if img.format != "PNG":
                raise HTTPException(status_code=502, detail=f"远端返回的图像格式不是 PNG（实际为 {img.format}）")
            img.verify()
        with Image.open(io.BytesIO(image_bytes)) as img:
            img.load()
            w, h = img.size
            if w <= 0 or h <= 0:
                raise HTTPException(status_code=502, detail=f"远端返回的 PNG 像素尺寸无效：{w}x{h}")
            return w, h
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise HTTPException(status_code=502, detail=f"远端返回的图像无法按 PNG 正常解码：{exc}") from exc


def _iter_mp4_boxes(data: bytes, start: int = 0, end: int | None = None):
    limit = len(data) if end is None else end
    pos = start
    while pos + 8 <= limit:
        size, box_type = struct.unpack(">I4s", data[pos : pos + 8])
        header = 8
        if size == 1:
            if pos + 16 > limit:
                raise HTTPException(status_code=502, detail="远端返回的 MP4 扩展盒长度损坏")
            size = struct.unpack(">Q", data[pos + 8 : pos + 16])[0]
            header = 16
        elif size == 0:
            size = limit - pos
        if size < header or pos + size > limit:
            raise HTTPException(status_code=502, detail="远端返回的 MP4 盒边界越界")
        yield box_type, pos + header, pos + size
        pos += size


def validate_mp4_bytes(video_bytes: bytes) -> None:
    """Validate ISO BMFF MP4 container structure: must contain valid `ftyp` and `moov -> trak -> mdia -> hdlr(vide)`."""
    if len(video_bytes) < 32:
        raise HTTPException(status_code=502, detail="远端返回的视频文件过短，不是有效 MP4")

    has_ftyp = False
    moov_span: tuple[int, int] | None = None
    for box_type, payload_start, box_end in _iter_mp4_boxes(video_bytes):
        if box_type == b"ftyp":
            has_ftyp = True
        elif box_type == b"moov":
            moov_span = (payload_start, box_end)

    if not has_ftyp or moov_span is None:
        raise HTTPException(status_code=502, detail="远端返回的视频不是有效的 MP4（缺少 ftyp 或 moov 盒）")

    has_video_track = False
    for child_type, c_start, c_end in _iter_mp4_boxes(video_bytes, moov_span[0], moov_span[1]):
        if child_type != b"trak":
            continue
        for trak_child, t_start, t_end in _iter_mp4_boxes(video_bytes, c_start, c_end):
            if trak_child != b"mdia":
                continue
            for mdia_child, m_start, m_end in _iter_mp4_boxes(video_bytes, t_start, t_end):
                # FullBox: version(1) + flags(3) + pre_defined(4) + handler_type(4)
                if mdia_child == b"hdlr" and m_end - m_start >= 12 and video_bytes[m_start + 8 : m_start + 12] == b"vide":
                    has_video_track = True
                    break
            if has_video_track:
                break
        if has_video_track:
            break

    if not has_video_track:
        raise HTTPException(status_code=502, detail="远端返回的 MP4 容器中不包含有效的视频轨（mdia/hdlr=vide）")


def parse_remote_health_payload(data: Any, remote_url: str) -> dict[str, Any]:
    if not isinstance(data, dict):
        return {"status": "error", "remote_url": remote_url, "detail": "远端 /health 返回了非对象 JSON 响应"}

    status = data.get("status")
    if not isinstance(status, str) or status not in ALLOWED_REMOTE_HEALTH_STATUSES:
        return {"status": "error", "remote_url": remote_url, "detail": f"远端 /health 的 status 字段无效：{status!r}"}

    busy = data.get("busy", False)
    if not isinstance(busy, bool):
        return {"status": "error", "remote_url": remote_url, "detail": f"远端 /health 的 busy 字段不是布尔值：{busy!r}"}

    vram_gb = data.get("vram_gb")
    if vram_gb is not None and (not _is_finite_number(vram_gb) or vram_gb <= 0):
        return {"status": "error", "remote_url": remote_url, "detail": f"远端 /health 的 vram_gb 字段无效：{vram_gb!r}"}

    gpu = data.get("gpu")
    if gpu is not None and not isinstance(gpu, str):
        return {"status": "error", "remote_url": remote_url, "detail": "远端 /health 的 gpu 字段不是字符串"}

    model = data.get("model")
    if model is not None and not isinstance(model, str):
        return {"status": "error", "remote_url": remote_url, "detail": "远端 /health 的 model 字段不是字符串"}

    error = data.get("error")
    if error is not None and not isinstance(error, str):
        error = str(error)

    return {
        "status": status,
        "load_stage": data.get("load_stage") if isinstance(data.get("load_stage"), str) else None,
        "instance_id": data.get("instance_id") if isinstance(data.get("instance_id"), str) else None,
        "model": model,
        "model_key": data.get("model_key") if isinstance(data.get("model_key"), str) else None,
        "capability": data.get("capability") if isinstance(data.get("capability"), str) else "image",
        "runtime": data.get("runtime") if isinstance(data.get("runtime"), str) else None,
        "supports_vision": bool(data.get("supports_vision", False)),
        "lora_path": data.get("lora_path") if isinstance(data.get("lora_path"), str) else None,
        "gpu": gpu,
        "vram_gb": round(float(vram_gb), 1) if vram_gb is not None else None,
        "dtype": data.get("dtype") if isinstance(data.get("dtype"), str) else None,
        "busy": busy,
        "error": error,
        "remote_url": remote_url,
    }


def parse_remote_generate_payload(resp: httpx.Response, req: GenerateRequest) -> tuple[bytes, dict[str, Any]]:
    try:
        data = resp.json()
    except ValueError as exc:
        raise HTTPException(status_code=502, detail=f"远端返回了非 JSON 响应：{exc}") from exc

    if not isinstance(data, dict):
        raise HTTPException(status_code=502, detail="远端返回的生成响应不是 JSON 对象")

    raw_b64 = data.get("image_base64")
    if not isinstance(raw_b64, str) or not raw_b64:
        raise HTTPException(status_code=502, detail="远端响应缺少有效的 image_base64 字符串")

    try:
        image_bytes = base64.b64decode(raw_b64, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise HTTPException(status_code=502, detail=f"远端返回的 Base64 图像解码失败：{exc}") from exc

    actual_w, actual_h = validate_png_bytes(image_bytes)

    seed = data.get("seed")
    if seed is not None and (not _is_int(seed) or not 0 <= seed <= MAX_SEED):
        raise HTTPException(status_code=502, detail="远端返回的 seed 字段类型或范围无效")

    elapsed_sec = data.get("elapsed_sec")
    if elapsed_sec is not None and (not _is_finite_number(elapsed_sec) or elapsed_sec < 0):
        raise HTTPException(status_code=502, detail="远端返回的 elapsed_sec 字段无效")

    width = data.get("width", req.width)
    height = data.get("height", req.height)
    steps = data.get("steps", req.steps)
    guidance_scale = data.get("guidance_scale", req.guidance_scale)
    model = data.get("model", os.getenv("MODEL_ID", "purplesmartai/pony-v7-base"))

    if not (_is_int(width) and 512 <= width <= 1536 and width % 16 == 0):
        raise HTTPException(status_code=502, detail=f"远端返回的 width 字段无效：{width!r}")
    if not (_is_int(height) and 512 <= height <= 1536 and height % 16 == 0):
        raise HTTPException(status_code=502, detail=f"远端返回的 height 字段无效：{height!r}")
    if not (_is_int(steps) and 1 <= steps <= 60):
        raise HTTPException(status_code=502, detail=f"远端返回的 steps 字段无效：{steps!r}")
    if not (_is_finite_number(guidance_scale) and 0.0 <= float(guidance_scale) <= 15.0):
        raise HTTPException(status_code=502, detail=f"远端返回的 guidance_scale 字段无效：{guidance_scale!r}")
    if not isinstance(model, str) or not model.strip():
        raise HTTPException(status_code=502, detail="远端返回的 model 字段无效")

    if "model_key" in data:
        model_key = data["model_key"]
        if not isinstance(model_key, str) or not model_key.strip():
            raise HTTPException(status_code=502, detail="远端返回的 model_key 字段无效")
        clean_model_key: str | None = model_key.strip()
    else:
        clean_model_key = None

    meta = {
        "width": width,
        "height": height,
        "actual_width": actual_w,
        "actual_height": actual_h,
        "steps": steps,
        "guidance_scale": float(guidance_scale),
        "seed": seed,
        "elapsed_sec": round(float(elapsed_sec), 2) if elapsed_sec is not None else None,
        "model": model.strip(),
        "model_key": clean_model_key,
    }
    return image_bytes, meta


def parse_remote_video_payload(resp: httpx.Response, req: VideoGenerateRequest) -> tuple[bytes, dict[str, Any]]:
    try:
        data = resp.json()
    except ValueError as exc:
        raise HTTPException(status_code=502, detail=f"远端返回了非 JSON 响应：{exc}") from exc

    if not isinstance(data, dict):
        raise HTTPException(status_code=502, detail="远端返回的视频响应不是 JSON 对象")

    raw_b64 = data.get("video_base64")
    if not isinstance(raw_b64, str) or not raw_b64:
        raise HTTPException(status_code=502, detail="远端响应缺少有效的 video_base64 字符串")

    try:
        video_bytes = base64.b64decode(raw_b64, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise HTTPException(status_code=502, detail=f"远端返回的 Base64 视频解码失败：{exc}") from exc

    validate_mp4_bytes(video_bytes)

    seed = data.get("seed")
    if seed is not None and (not _is_int(seed) or not 0 <= seed <= MAX_SEED):
        raise HTTPException(status_code=502, detail="远端返回的 seed 字段类型或范围无效")

    elapsed_sec = data.get("elapsed_sec")
    if elapsed_sec is not None and (not _is_finite_number(elapsed_sec) or elapsed_sec < 0):
        raise HTTPException(status_code=502, detail="远端返回的 elapsed_sec 字段无效")

    width = data.get("width", req.width)
    height = data.get("height", req.height)
    num_frames = data.get("num_frames", req.num_frames)
    fps = data.get("fps", req.fps)
    steps = data.get("steps", req.steps)
    guidance_scale = data.get("guidance_scale", req.guidance_scale)
    model = data.get("model", "unknown")

    if not (_is_int(width) and 256 <= width <= 1280 and width % 16 == 0):
        raise HTTPException(status_code=502, detail=f"远端返回的视频 width 字段无效：{width!r}")
    if not (_is_int(height) and 256 <= height <= 1280 and height % 16 == 0):
        raise HTTPException(status_code=502, detail=f"远端返回的视频 height 字段无效：{height!r}")
    if not (_is_int(num_frames) and 9 <= num_frames <= 161):
        raise HTTPException(status_code=502, detail=f"远端返回的 num_frames 字段无效：{num_frames!r}")
    if not (_is_int(fps) and 6 <= fps <= 30):
        raise HTTPException(status_code=502, detail=f"远端返回的 fps 字段无效：{fps!r}")
    if not (_is_int(steps) and 1 <= steps <= 80):
        raise HTTPException(status_code=502, detail=f"远端返回的 steps 字段无效：{steps!r}")
    if not (_is_finite_number(guidance_scale) and 0.0 <= float(guidance_scale) <= 15.0):
        raise HTTPException(status_code=502, detail=f"远端返回的 guidance_scale 字段无效：{guidance_scale!r}")
    if not isinstance(model, str) or not model.strip():
        raise HTTPException(status_code=502, detail="远端返回的 model 字段无效")

    if "model_key" in data:
        model_key = data["model_key"]
        if not isinstance(model_key, str) or not model_key.strip():
            raise HTTPException(status_code=502, detail="远端返回的视频 model_key 字段无效")
        clean_model_key: str | None = model_key.strip()
    else:
        clean_model_key = None

    meta = {
        "width": width,
        "height": height,
        "num_frames": num_frames,
        "fps": fps,
        "steps": steps,
        "guidance_scale": float(guidance_scale),
        "seed": seed,
        "elapsed_sec": round(float(elapsed_sec), 2) if elapsed_sec is not None else None,
        "model": model.strip(),
        "model_key": clean_model_key,
    }
    return video_bytes, meta


def parse_remote_chat_payload(resp: httpx.Response) -> dict[str, Any]:
    try:
        data = resp.json()
    except ValueError as exc:
        raise HTTPException(status_code=502, detail=f"远端对话响应不是合法 JSON：{exc}") from exc

    if not isinstance(data, dict) or not isinstance(data.get("reply"), str):
        raise HTTPException(status_code=502, detail="远端对话响应缺少字符串 reply 字段")

    elapsed_sec = data.get("elapsed_sec")
    if elapsed_sec is not None and (not _is_finite_number(elapsed_sec) or elapsed_sec < 0):
        raise HTTPException(status_code=502, detail="远端对话响应的 elapsed_sec 字段无效")

    raw_usage = data.get("usage")
    usage: dict[str, int] = {}
    if raw_usage is not None:
        if not isinstance(raw_usage, dict):
            raise HTTPException(status_code=502, detail="远端对话响应的 usage 字段不是对象")
        for k, v in raw_usage.items():
            if not isinstance(k, str) or not _is_int(v) or v < 0:
                raise HTTPException(status_code=502, detail=f"远端对话响应的 usage.{k} 字段无效")
            usage[k] = v

    model = data.get("model")
    if model is not None and (not isinstance(model, str) or not model.strip()):
        raise HTTPException(status_code=502, detail="远端对话响应的 model 字段无效")

    if "model_key" in data:
        model_key = data["model_key"]
        if not isinstance(model_key, str) or not model_key.strip():
            raise HTTPException(status_code=502, detail="远端对话响应的 model_key 字段无效")
        clean_model_key: str | None = model_key.strip()
    else:
        clean_model_key = None

    return {
        "reply": data["reply"],
        "usage": usage,
        "elapsed_sec": round(float(elapsed_sec), 2) if elapsed_sec is not None else None,
        "model": model.strip() if isinstance(model, str) else None,
        "model_key": clean_model_key,
    }


def validate_history_id(record_id: str) -> str:
    if not isinstance(record_id, str) or not _HISTORY_ID_RE.fullmatch(record_id):
        raise HTTPException(status_code=400, detail="无效的图片记录 ID")
    return record_id


def _extract_image_filename(record: dict[str, Any], images_dir: Path) -> str | None:
    url_name: str | None = None
    image_url = record.get("image_url")
    if image_url is not None and image_url != "":
        if not isinstance(image_url, str) or not image_url.startswith("/images/"):
            raise HTTPException(status_code=400, detail="图片记录中的文件路径无效，已拒绝删除")
        candidate = image_url[len("/images/") :]
        if not _SAFE_PNG_FILENAME_RE.fullmatch(candidate):
            raise HTTPException(status_code=400, detail="图片记录中的文件名无效（仅支持本地 PNG），已拒绝删除")
        url_name = candidate

    file_name: str | None = None
    image_file = record.get("image_file")
    if image_file is not None and image_file != "":
        if not isinstance(image_file, str):
            raise HTTPException(status_code=400, detail="图片记录中的本地路径无效，已拒绝删除")
        p = Path(image_file)
        candidate = p.name
        if ".." in p.parts or not _SAFE_PNG_FILENAME_RE.fullmatch(candidate):
            raise HTTPException(status_code=400, detail="图片记录中的本地文件名无效（仅支持本地 PNG），已拒绝删除")
        try:
            same_dir = not p.parent.is_symlink() and p.parent.resolve() == images_dir.resolve()
        except OSError as exc:
            raise HTTPException(status_code=400, detail="无法校验图片记录路径，已拒绝删除") from exc
        if not same_dir:
            raise HTTPException(status_code=400, detail="图片记录指向目录外路径，已拒绝删除")
        file_name = candidate

    if url_name is not None and file_name is not None and url_name != file_name:
        raise HTTPException(status_code=400, detail="图片记录中的 image_url 与 image_file 不一致，已拒绝删除")

    return url_name or file_name


def _extract_kept_image_relpaths(record: dict[str, Any], images_dir: Path) -> set[str]:
    relpaths: set[str] = set()
    image_url = record.get("image_url")
    if isinstance(image_url, str) and image_url and "\x00" not in image_url:
        try:
            parsed = urlparse(image_url)
        except ValueError:
            parsed = None
        if parsed is not None and not parsed.scheme and not parsed.netloc and parsed.path:
            for raw_path in (parsed.path, unquote(parsed.path)):
                if "\x00" in raw_path:
                    continue
                norm_path = posixpath.normpath(raw_path)
                if norm_path.startswith("/images/"):
                    rel = norm_path[len("/images/") :]
                    if rel and rel not in {".", ".."} and not rel.startswith("/") and ".." not in rel.split("/"):
                        relpaths.add(rel)

    image_file = record.get("image_file")
    if isinstance(image_file, str) and image_file and "\x00" not in image_file:
        p = Path(image_file)
        if ".." not in p.parts:
            try:
                rel_p = p.relative_to(images_dir)
            except ValueError:
                rel_p = None
            if rel_p is None:
                try:
                    if not p.parent.is_symlink():
                        rel_p = p.resolve().relative_to(images_dir.resolve())
                except (OSError, ValueError):
                    rel_p = None
            if rel_p is not None and rel_p.parts and not any(part in {"", ".", ".."} for part in rel_p.parts):
                relpaths.add(rel_p.as_posix())
    return relpaths


def _read_jsonl_unlocked(file_path: Path) -> tuple[bytes, list[tuple[str, dict[str, Any]]], bool]:
    """Read and parse a regular JSONL file without following symlinks (caller must hold file_lock)."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(str(file_path), flags)
    except FileNotFoundError:
        return b"", [], False
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.EISDIR):
            raise HTTPException(
                status_code=400,
                detail=f"历史记录文件 {file_path.name} 不是常规文件（可能是符号链接或目录），已拒绝访问",
            ) from exc
        raise HTTPException(status_code=500, detail=f"无法打开历史记录文件 {file_path.name}") from exc

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise HTTPException(
                status_code=400,
                detail=f"历史记录文件 {file_path.name} 不是常规文件，已拒绝访问",
            )
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            raw_bytes = fh.read()
    finally:
        if fd >= 0:
            os.close(fd)

    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=500, detail=f"历史记录文件 {file_path.name} UTF-8 编码损坏") from exc

    entries: list[tuple[str, dict[str, Any]]] = []
    # Match physical newline semantics (LF / CRLF / CR) without splitting on Unicode U+2028/U+2029 inside JSON strings.
    for line_no, raw_line in enumerate(io.StringIO(text, newline=None), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError as exc:
            raise HTTPException(
                status_code=500,
                detail=f"历史记录文件 {file_path.name} 第 {line_no} 行 JSON 格式损坏：{exc}",
            ) from exc
        if not isinstance(parsed, dict):
            raise HTTPException(
                status_code=500,
                detail=f"历史记录文件 {file_path.name} 第 {line_no} 行不是 JSON 对象",
            )
        entries.append((line, parsed))
    return raw_bytes, entries, True


def read_jsonl_records(file_path: Path) -> list[dict[str, Any]]:
    with file_lock(lock_path_for(file_path)):
        _, entries, _ = _read_jsonl_unlocked(file_path)
        return [parsed for _, parsed in entries]


def _is_loopback_url(url: str) -> bool:
    try:
        host = (urlparse(url).hostname or "").lower()
    except ValueError:
        return False
    return host in ("127.0.0.1", "localhost", "::1")


class InferenceService:
    """Shared async client for health, chat, image, and video inference + local history persistence."""

    def __init__(
        self,
        *,
        remote_url: str,
        output_dir: Path,
        timeout: float = 300.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.remote_url = remote_url.rstrip("/")
        self.output_dir = output_dir
        self.images_dir = output_dir / "images"
        self.videos_dir = output_dir / "videos"
        self.image_history_file = output_dir / "history.jsonl"
        self.video_history_file = output_dir / "video_history.jsonl"
        self.chat_history_file = output_dir / "chat_history.jsonl"
        self.timeout = timeout
        self.transport = transport
        self._lock = asyncio.Lock()
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.videos_dir.mkdir(parents=True, exist_ok=True)

    def build_client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self.remote_url,
            timeout=httpx.Timeout(self.timeout, connect=5.0),
            transport=self.transport,
            trust_env=not _is_loopback_url(self.remote_url),
        )

    def _endpoint_url(self, path: str, base_url_override: str | None) -> tuple[str, str]:
        if base_url_override:
            base = base_url_override.rstrip("/")
            return f"{base}{path}", base
        return path, self.remote_url

    async def health(self, client: httpx.AsyncClient, *, base_url_override: str | None = None) -> dict[str, Any]:
        target, effective_base = self._endpoint_url("/health", base_url_override)
        try:
            resp = await client.get(target, timeout=3.0)
        except httpx.RequestError as exc:
            return {
                "status": "disconnected",
                "remote_url": effective_base,
                "detail": f"无法连接远端推理服务 ({effective_base})，请确认已启动隧道（make tunnel 或 cws tunnel start）：{exc}",
            }

        if resp.status_code >= 400:
            return {"status": "error", "remote_url": effective_base, "detail": extract_error_detail(resp)}

        try:
            data = resp.json()
        except ValueError as exc:
            return {
                "status": "error",
                "remote_url": effective_base,
                "detail": f"远端 /health 返回了非 JSON 响应：{exc}",
            }

        return parse_remote_health_payload(data, effective_base)

    async def generate_image(
        self,
        client: httpx.AsyncClient,
        req: GenerateRequest,
        *,
        base_url_override: str | None = None,
    ) -> dict[str, Any]:
        target, effective_base = self._endpoint_url("/generate", base_url_override)
        try:
            resp = await client.post(target, json=req.model_dump())
        except httpx.TimeoutException as exc:
            raise HTTPException(
                status_code=504,
                detail=f"远端生图超时（超过 {int(self.timeout)} 秒），可调小分辨率或步数后重试",
            ) from exc
        except httpx.RequestError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"无法连接 Colab 推理服务 ({effective_base})，请先确认隧道正在运行：{exc}",
            ) from exc

        if resp.status_code >= 400:
            raise HTTPException(status_code=resp.status_code, detail=extract_error_detail(resp))

        image_bytes, meta = parse_remote_generate_payload(resp, req)
        now = datetime.now(UTC)
        record_id = f"{now.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        filename = f"{record_id}.png"
        image_path = self.images_dir / filename

        record = {
            "id": record_id,
            "kind": "image",
            "created_at": now.isoformat(),
            "prompt": req.prompt,
            "negative_prompt": req.negative_prompt,
            "width": meta["width"],
            "height": meta["height"],
            "steps": meta["steps"],
            "guidance_scale": meta["guidance_scale"],
            "seed": meta["seed"],
            "elapsed_sec": meta["elapsed_sec"],
            "model": meta["model"],
            "model_key": meta.get("model_key"),
            "image_url": f"/images/{filename}",
            "image_file": str(image_path),
        }

        async with self._lock:
            try:
                atomic_write_bytes(image_path, image_bytes)
            except OSError as exc:
                raise HTTPException(status_code=500, detail=f"保存本地图片失败：{exc}") from exc

            try:
                append_jsonl_safe(self.image_history_file, json.dumps(record, ensure_ascii=False))
            except OSError as exc:
                image_path.unlink(missing_ok=True)
                raise HTTPException(status_code=500, detail=f"写入本地历史记录失败，已回滚本次图片：{exc}") from exc

        return record

    async def generate_video(
        self,
        client: httpx.AsyncClient,
        req: VideoGenerateRequest,
        *,
        base_url_override: str | None = None,
    ) -> dict[str, Any]:
        target, effective_base = self._endpoint_url("/generate_video", base_url_override)
        video_timeout = max(self.timeout, 900.0)
        try:
            resp = await client.post(target, json=req.model_dump(), timeout=video_timeout)
        except httpx.TimeoutException as exc:
            raise HTTPException(
                status_code=504,
                detail=f"远端生视频超时（超过 {int(video_timeout)} 秒），可减少帧数或步数后重试",
            ) from exc
        except httpx.RequestError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"无法连接 Colab 推理服务 ({effective_base})，请先确认隧道正在运行：{exc}",
            ) from exc

        if resp.status_code >= 400:
            raise HTTPException(status_code=resp.status_code, detail=extract_error_detail(resp))

        video_bytes, meta = parse_remote_video_payload(resp, req)
        now = datetime.now(UTC)
        record_id = f"{now.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        filename = f"{record_id}.mp4"
        video_path = self.videos_dir / filename

        record = {
            "id": record_id,
            "kind": "video",
            "created_at": now.isoformat(),
            "prompt": req.prompt,
            "negative_prompt": req.negative_prompt,
            "width": meta["width"],
            "height": meta["height"],
            "num_frames": meta["num_frames"],
            "fps": meta["fps"],
            "steps": meta["steps"],
            "guidance_scale": meta["guidance_scale"],
            "seed": meta["seed"],
            "elapsed_sec": meta["elapsed_sec"],
            "model": meta["model"],
            "model_key": meta.get("model_key"),
            "video_url": f"/videos/{filename}",
            "video_file": str(video_path),
        }

        async with self._lock:
            try:
                atomic_write_bytes(video_path, video_bytes)
            except OSError as exc:
                raise HTTPException(status_code=500, detail=f"保存本地视频失败：{exc}") from exc

            try:
                append_jsonl_safe(self.video_history_file, json.dumps(record, ensure_ascii=False))
            except OSError as exc:
                video_path.unlink(missing_ok=True)
                raise HTTPException(status_code=500, detail=f"写入视频历史记录失败，已回滚本次视频：{exc}") from exc

        return record

    async def chat(
        self,
        client: httpx.AsyncClient,
        req: ChatRequest,
        *,
        base_url_override: str | None = None,
    ) -> dict[str, Any]:
        target, effective_base = self._endpoint_url("/chat", base_url_override)
        payload = {
            "messages": [m.model_dump() for m in req.messages],
            "max_tokens": req.max_tokens,
            "temperature": req.temperature,
            "top_p": req.top_p,
            "seed": req.seed,
        }
        try:
            resp = await client.post(target, json=payload)
        except httpx.TimeoutException as exc:
            raise HTTPException(status_code=504, detail=f"远端对话推理超时（超过 {int(self.timeout)} 秒）") from exc
        except httpx.RequestError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"无法连接 Colab 推理服务 ({effective_base})，请先确认隧道正在运行：{exc}",
            ) from exc

        if resp.status_code >= 400:
            raise HTTPException(status_code=resp.status_code, detail=extract_error_detail(resp))

        parsed = parse_remote_chat_payload(resp)
        now = datetime.now(UTC)
        conv_id = req.conversation_id or f"conv_{now.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        record = {
            "id": f"{now.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}",
            "kind": "chat",
            "conversation_id": conv_id,
            "created_at": now.isoformat(),
            "messages": payload["messages"],
            "reply": parsed["reply"],
            "usage": parsed["usage"],
            "elapsed_sec": parsed["elapsed_sec"],
            "model": parsed["model"],
            "model_key": parsed["model_key"],
        }

        async with self._lock:
            try:
                append_jsonl_safe(self.chat_history_file, json.dumps(record, ensure_ascii=False))
            except OSError as exc:
                raise HTTPException(status_code=500, detail=f"写入对话历史失败：{exc}") from exc

        return record

    def _delete_image_sync(self, image_id: str) -> dict[str, Any]:
        validate_history_id(image_id)
        with file_lock(lock_path_for(self.image_history_file)):
            original_bytes, entries, exists = _read_jsonl_unlocked(self.image_history_file)
            if not exists:
                raise HTTPException(status_code=404, detail=f"未找到图片记录：{image_id}")

            kept_lines: list[str] = []
            kept_records: list[dict[str, Any]] = []
            removed_records: list[dict[str, Any]] = []
            for line, parsed in entries:
                if parsed.get("id") == image_id:
                    removed_records.append(parsed)
                else:
                    kept_lines.append(line)
                    kept_records.append(parsed)

            if not removed_records:
                raise HTTPException(status_code=404, detail=f"未找到图片记录：{image_id}")
            if len(removed_records) > 1:
                raise HTTPException(
                    status_code=409,
                    detail=f"历史记录中存在多条相同 ID（{image_id}），为避免误删已拒绝操作",
                )

            target_filename = _extract_image_filename(removed_records[0], self.images_dir)

            kept_relpaths: set[str] = set()
            for rec in kept_records:
                kept_relpaths.update(_extract_kept_image_relpaths(rec, self.images_dir))

            dir_fd: int | None = None
            unlink_target: str | None = None
            deleted_files: list[str] = []
            try:
                if target_filename is not None:
                    try:
                        dir_fd = os.open(
                            str(self.images_dir),
                            os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                        )
                    except FileNotFoundError:
                        dir_fd = None
                    except OSError as exc:
                        if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                            raise HTTPException(
                                status_code=400,
                                detail="本地图片目录异常（符号链接或非目录），已拒绝删除",
                            ) from exc
                        raise HTTPException(
                            status_code=500,
                            detail="无法访问本地图片目录，已取消删除",
                        ) from exc

                if dir_fd is not None and target_filename is not None:
                    try:
                        target_st = os.lstat(target_filename, dir_fd=dir_fd)
                    except FileNotFoundError:
                        target_st = None
                    except OSError as exc:
                        raise HTTPException(
                            status_code=500,
                            detail="无法检查目标图片文件状态，已取消删除",
                        ) from exc

                    if target_st is not None:
                        if not stat.S_ISREG(target_st.st_mode):
                            raise HTTPException(
                                status_code=400,
                                detail="目标图片路径不是常规文件（可能是符号链接或目录），已拒绝删除",
                            )
                        shared_on_fs = target_filename in kept_relpaths
                        if not shared_on_fs:
                            target_identity = (target_st.st_dev, target_st.st_ino)
                            for kept_rel in kept_relpaths:
                                for stat_fn in (os.lstat, os.stat):
                                    try:
                                        kept_st = stat_fn(kept_rel, dir_fd=dir_fd)
                                    except OSError:
                                        continue
                                    if (kept_st.st_dev, kept_st.st_ino) == target_identity:
                                        shared_on_fs = True
                                        break
                                if shared_on_fs:
                                    break

                        if not shared_on_fs:
                            unlink_target = target_filename

                new_content = ("\n".join(kept_lines) + "\n") if kept_lines else ""
                try:
                    atomic_write_text(self.image_history_file, new_content)
                except OSError as exc:
                    raise HTTPException(status_code=500, detail="更新本地历史记录失败") from exc

                if dir_fd is not None and unlink_target is not None:
                    try:
                        os.unlink(unlink_target, dir_fd=dir_fd)
                        deleted_files.append(unlink_target)
                    except FileNotFoundError:
                        pass
                    except OSError as exc:
                        try:
                            atomic_write_bytes(self.image_history_file, original_bytes)
                        except OSError:
                            pass
                        raise HTTPException(
                            status_code=500,
                            detail="删除本地图片文件失败，请检查文件权限",
                        ) from exc
            finally:
                if dir_fd is not None:
                    os.close(dir_fd)

            return {
                "deleted": True,
                "id": image_id,
                "removed_records": 1,
                "file_deleted": bool(deleted_files),
                "deleted_files": deleted_files,
                "remaining": len(kept_records),
            }

    async def delete_image(self, image_id: str) -> dict[str, Any]:
        validate_history_id(image_id)
        async with self._lock:
            return await asyncio.to_thread(self._delete_image_sync, image_id)
