#!/usr/bin/env python3
"""Remote helper executed on Colab VM for immutable-revision Drive sync & verified atomic NVMe staging."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import sys
import threading
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

MANIFEST_NAME = ".cws_manifest.json"
CURRENT_PTR_NAME = "current.json"
JSON_START = "CWS_JSON_START"
JSON_END = "CWS_JSON_END"
_LOADABLE_BIN_WEIGHT_RE = re.compile(
    r"^(?:model|pytorch_model|diffusion_pytorch_model|consolidated|weights)(?:[-.].*)?\.(?:bin|pt|pth)$",
    re.IGNORECASE,
)
_SHARD_INDEX_RE = re.compile(
    r"(?:\.(?:safetensors|bin)\.index(?:\.[^.]+)?\.json|\.[^.]+\.(?:safetensors|bin)\.index\.json)$"
)
_NUMBERED_SHARD_RE = re.compile(
    r"^(?P<prefix>.+)-(?P<idx>\d+)-of-(?P<total>\d+)(?P<suffix>(?:\.[^.]+)*)\.(?P<ext>safetensors|bin|gguf)$",
    re.IGNORECASE,
)
_TOKENIZER_VOCAB_FILES = (
    "vocab.json",
    "tokenizer.json",
    "tokenizer.model",
    "spiece.model",
    "sentencepiece.bpe.model",
)
_DIFFUSERS_WEIGHT_COMPONENTS = (
    "unet",
    "transformer",
    "vae",
    "text_encoder",
    "text_encoder_2",
    "text_encoder_3",
    "prior",
    "decoder",
    "image_encoder",
)


def emit_json(payload: dict[str, Any]) -> None:
    print(JSON_START, flush=True)
    print(json.dumps(payload, ensure_ascii=False), flush=True)
    print(JSON_END, flush=True)


def _assert_within_root(target: Path, allowed_root: str | None, label: str) -> Path:
    resolved = target.resolve()
    if allowed_root:
        root_resolved = Path(allowed_root).resolve()
        if not resolved.is_relative_to(root_resolved):
            raise RuntimeError(f"{label} 路径越界：{resolved} 不在允许的根目录 {root_resolved} 内")
    return resolved


def _assert_clean_path_within_root(
    raw_path: Path,
    allowed_root: str | None,
    label: str,
    *,
    allow_target_symlink: bool = False,
) -> Path:
    """Verify NO path component under `allowed_root` is a symlink and the resolved target stays within `allowed_root`."""
    if not allow_target_symlink and raw_path.is_symlink():
        raise RuntimeError(f"{label} 禁止为符号链接：{raw_path}")

    if allowed_root:
        root_raw = Path(allowed_root)
        root_resolved = root_raw.resolve()
        rel_parts: tuple[str, ...] | None = None
        for base in (root_raw, root_resolved):
            try:
                rel_parts = raw_path.relative_to(base).parts
                break
            except ValueError:
                continue

        if rel_parts is not None:
            cur = root_resolved
            for idx, part in enumerate(rel_parts):
                if part in ("", ".", ".."):
                    raise RuntimeError(f"{label} 包含非法路径片段：{raw_path}")
                cur = cur / part
                is_last = idx == len(rel_parts) - 1
                if not (is_last and allow_target_symlink) and cur.is_symlink():
                    raise RuntimeError(f"{label} 路径中包含符号链接：{cur}")

        check_target = (raw_path.parent.resolve() / raw_path.name) if allow_target_symlink else raw_path.resolve()
        if not check_target.is_relative_to(root_resolved):
            raise RuntimeError(f"{label} 路径越界：{check_target} 不在允许的根目录 {root_resolved} 内")
        return check_target

    return raw_path if allow_target_symlink else raw_path.resolve()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _walk_verified_files(root: Path) -> list[Path]:
    """Walk directory tree strictly rejecting ANY symlink and verifying every resolved path stays inside root."""
    root_resolved = root.resolve()
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root_resolved, followlinks=False):
        cur_dir = Path(dirpath)
        for dname in list(dirnames):
            sub = cur_dir / dname
            if sub.is_symlink():
                raise RuntimeError(f"同步目录中禁止包含符号链接目录：{sub}")
        for fname in sorted(filenames):
            fpath = cur_dir / fname
            if fpath.is_symlink():
                raise RuntimeError(f"同步目录中禁止包含符号链接文件：{fpath}")
            if fname in (MANIFEST_NAME, CURRENT_PTR_NAME):
                continue
            fresolved = fpath.resolve()
            if not fresolved.is_relative_to(root_resolved):
                raise RuntimeError(f"同步文件路径越界：{fresolved} 不在 {root_resolved} 内")
            files.append(fresolved)
    files.sort()
    return files


def build_inventory(root: Path, workers: int = 8) -> tuple[dict[str, dict[str, Any]], int]:
    """Return {rel_posix_path: {size, sha256}} and total bytes for all verified files under root."""
    if not root.exists():
        return {}, 0
    root_resolved = root.resolve()
    files = _walk_verified_files(root_resolved)
    if not files:
        return {}, 0

    def _entry(p: Path) -> tuple[str, dict[str, Any]]:
        rel = p.relative_to(root_resolved).as_posix()
        return rel, {"size": p.stat().st_size, "sha256": sha256_file(p)}

    inventory: dict[str, dict[str, Any]] = {}
    total_bytes = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for rel, meta in pool.map(_entry, files):
            inventory[rel] = meta
            total_bytes += int(meta["size"])
    return inventory, total_bytes


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".tmp_{path.name}_{uuid.uuid4().hex[:8]}")
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def resolve_active_revision_dir(base_dir: Path) -> tuple[Path, dict[str, Any]]:
    """Resolve immutable `current.json -> revisions/<rev_id>` if present, strictly rejecting any symlinks."""
    if base_dir.is_symlink():
        raise RuntimeError(f"缓存根目录禁止为符号链接：{base_dir}")
    base_resolved = base_dir.resolve()
    ptr_file = base_resolved / CURRENT_PTR_NAME
    if ptr_file.is_symlink():
        raise RuntimeError(f"禁止符号链接指针文件：{ptr_file}")
    if ptr_file.is_file():
        ptr = json.loads(ptr_file.read_text(encoding="utf-8"))
        rev_id = str(ptr.get("revision_id", "")).strip()
        if not rev_id or "/" in rev_id or ".." in rev_id or rev_id in (".", ".."):
            raise RuntimeError(f"指针文件 {ptr_file} 中的 revision_id 非法：{rev_id!r}")
        revisions_dir = base_resolved / "revisions"
        if revisions_dir.is_symlink():
            raise RuntimeError(f"禁止符号链接版本根目录：{revisions_dir}")
        raw_rev_dir = revisions_dir / rev_id
        if raw_rev_dir.is_symlink():
            raise RuntimeError(f"禁止符号链接版本目录：{raw_rev_dir}")
        rev_dir = raw_rev_dir.resolve()
        if not rev_dir.is_relative_to(base_resolved) or not rev_dir.is_dir():
            raise RuntimeError(f"指针指向的版本目录不存在或越界：{rev_dir}")
        manifest_path = rev_dir / MANIFEST_NAME
        if manifest_path.is_symlink():
            raise RuntimeError(f"禁止符号链接清单文件：{manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
        return rev_dir, manifest

    manifest_path = base_resolved / MANIFEST_NAME
    if manifest_path.is_symlink():
        raise RuntimeError(f"禁止符号链接清单文件：{manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    return base_resolved, manifest


def cmd_check_cache(args: argparse.Namespace) -> None:
    target = _assert_clean_path_within_root(Path(args.dir), args.allowed_root or None, "缓存目录")
    if not target.is_dir():
        emit_json({"ok": True, "hit": False, "reason": "directory_missing"})
        return
    try:
        rev_dir, manifest = resolve_active_revision_dir(target)
    except Exception as exc:  # noqa: BLE001
        emit_json({"ok": True, "hit": False, "reason": f"invalid_pointer: {exc}"})
        return

    if not manifest or not isinstance(manifest.get("files"), dict) or not manifest["files"]:
        emit_json({"ok": True, "hit": False, "reason": "manifest_missing_or_empty"})
        return

    if args.expected_repo and manifest.get("repo_id") != args.expected_repo:
        emit_json(
            {
                "ok": True,
                "hit": False,
                "reason": f"repo_mismatch: cached={manifest.get('repo_id')!r} expected={args.expected_repo!r}",
            }
        )
        return

    if args.expected_revision and manifest.get("revision") != args.expected_revision:
        emit_json(
            {
                "ok": True,
                "hit": False,
                "reason": f"revision_mismatch: cached={manifest.get('revision')!r} expected={args.expected_revision!r}",
            }
        )
        return

    emit_json(
        {
            "ok": True,
            "hit": True,
            "revision_dir": str(rev_dir),
            "revision_id": manifest.get("revision_id"),
            "repo_id": manifest.get("repo_id"),
            "revision": manifest.get("revision"),
            "size_gb": manifest.get("size_gb"),
        }
    )


def _parse_pattern_args(flag_values: list[str] | None, json_raw: str | None, label: str) -> list[str]:
    patterns: list[str] = []
    for item in flag_values or []:
        cleaned = str(item).strip()
        if cleaned and cleaned not in patterns:
            patterns.append(cleaned)
    raw = (json_raw or "").strip()
    if raw:
        parsed = json.loads(raw)
        if not isinstance(parsed, list):
            raise TypeError(f"{label} JSON 必须是字符串列表")
        for item in parsed:
            if not isinstance(item, str):
                raise TypeError(f"{label} JSON 列表元素必须是字符串")
            cleaned = item.strip()
            if cleaned and cleaned not in patterns:
                patterns.append(cleaned)
    return patterns


def _is_loadable_weight_rel(rel: str, runtime: str = "") -> bool:
    base = rel.rsplit("/", 1)[-1]
    low = base.lower()
    rt = runtime.strip().lower()
    if rt == "llama_cpp":
        return low.endswith(".gguf")
    if rt in ("transformers", "vllm"):
        return low.endswith(".safetensors") or bool(_LOADABLE_BIN_WEIGHT_RE.match(base))
    return low.endswith((".safetensors", ".gguf")) or bool(_LOADABLE_BIN_WEIGHT_RE.match(base))


def _is_diffusers_component_decl(comp_name: str, comp_val: Any) -> bool:
    return (
        not comp_name.startswith("_")
        and isinstance(comp_val, list)
        and len(comp_val) == 2
        and isinstance(comp_val[0], str)
        and isinstance(comp_val[1], str)
        and bool(comp_val[0].strip())
        and bool(comp_val[1].strip())
    )


def _validate_downloaded_inventory(
    rev_dir: Path,
    inventory: dict[str, dict[str, Any]],
    *,
    runtime: str = "",
) -> None:
    """Validate that a downloaded snapshot contains actual loadable weights, complete shard sets & declared components."""
    rels = set(inventory.keys())
    rt = runtime.strip().lower()
    if not any(_is_loadable_weight_rel(rel, rt) for rel in rels):
        raise RuntimeError(
            "下载结果不包含任何可加载模型权重文件（.safetensors/.gguf/pytorch_model*.bin），请检查下载过滤规则或仓库权限"
        )
    if rt.startswith("diffusers_") and "model_index.json" not in rels:
        raise RuntimeError("下载不完整：Diffusers 模型缺少必需的 'model_index.json'，请检查下载过滤规则")
    if rt in ("transformers", "vllm") and "config.json" not in rels:
        raise RuntimeError("下载不完整：Transformers/vLLM 模型缺少必需的 'config.json'，请检查下载过滤规则")

    # 1. Verify every downloaded shard index has a complete `weight_map`
    indexed_shards_by_dir: dict[str, set[str]] = {}
    for rel in sorted(rels):
        if not _SHARD_INDEX_RE.search(rel.rsplit("/", 1)[-1]):
            continue
        idx_path = rev_dir / rel
        try:
            idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"分片索引文件 '{rel}' 无法解析：{exc}") from exc
        weight_map = idx_data.get("weight_map") if isinstance(idx_data, dict) else None
        if not isinstance(weight_map, dict) or not weight_map:
            raise RuntimeError(f"分片索引文件 '{rel}' 缺少有效 weight_map")
        parent_dir = rel.rsplit("/", 1)[0] if "/" in rel else ""
        referenced = sorted({str(v) for v in weight_map.values() if isinstance(v, str) and v})
        missing = [
            (f"{parent_dir}/{shard}" if parent_dir else shard)
            for shard in referenced
            if (f"{parent_dir}/{shard}" if parent_dir else shard) not in rels
        ]
        if missing:
            raise RuntimeError(f"下载不完整：分片索引 '{rel}' 缺少引用的分片文件 {missing[:5]}")
        indexed_shards_by_dir.setdefault(parent_dir, set()).update(
            f"{parent_dir}/{shard}" if parent_dir else shard for shard in referenced
        )

    # 2. Verify every numbered shard set is complete (1..N) AND (for safetensors/bin) covered by a shard index
    shard_groups: dict[tuple[str, str, int, str, str], dict[int, str]] = {}
    for rel in sorted(rels):
        parent_dir = rel.rsplit("/", 1)[0] if "/" in rel else ""
        base = rel.rsplit("/", 1)[-1]
        m = _NUMBERED_SHARD_RE.match(base)
        if not m:
            continue
        idx_num = int(m.group("idx"))
        total_num = int(m.group("total"))
        key = (parent_dir, m.group("prefix"), total_num, m.group("suffix"), m.group("ext").lower())
        shard_groups.setdefault(key, {})[idx_num] = rel

    for (parent_dir, prefix, total_num, suffix, ext), present in shard_groups.items():
        if total_num < 1 or set(present.keys()) != set(range(1, total_num + 1)):
            missing_nums = sorted(set(range(1, max(1, total_num) + 1)) - set(present.keys()))
            raise RuntimeError(
                f"下载不完整：分片权重 '{prefix}*-of-{total_num:05d}{suffix}.{ext}' 缺少分片编号 {missing_nums[:5]}"
            )
        if ext in ("safetensors", "bin"):
            covered = indexed_shards_by_dir.get(parent_dir, set())
            uncovered = sorted(set(present.values()) - covered)
            if uncovered:
                raise RuntimeError(
                    f"下载不完整：分片权重 {uncovered[:3]} 缺少对应的 .index.json 索引文件，请检查下载过滤规则"
                )

    # 3. Validate Diffusers `model_index.json` declared `[library, class]` components (skipping scalar settings & nulls)
    if "model_index.json" not in rels:
        return
    try:
        model_index = json.loads((rev_dir / "model_index.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"model_index.json 无法解析：{exc}") from exc
    if not isinstance(model_index, dict):
        raise TypeError("model_index.json 必须是 JSON 对象")

    for comp_name, comp_val in model_index.items():
        if not _is_diffusers_component_decl(comp_name, comp_val):
            continue
        prefix = f"{comp_name}/"
        comp_files = [r for r in rels if r.startswith(prefix)]
        if not comp_files:
            raise RuntimeError(f"下载不完整：model_index.json 声明的组件 '{comp_name}' 目录为空，请检查过滤规则")
        comp_cls = str(comp_val[1]).lower()
        if comp_name.startswith("tokenizer") or "tokenizer" in comp_cls:
            if not any(f"{prefix}{name}" in rels for name in _TOKENIZER_VOCAB_FILES):
                raise RuntimeError(f"下载不完整：分词器组件 '{comp_name}' 缺少词表/模型文件（如 vocab.json / tokenizer.json）")
            if "clip" in comp_cls and f"{prefix}tokenizer.json" not in rels:
                for clip_req in ("vocab.json", "merges.txt"):
                    if f"{prefix}{clip_req}" not in rels:
                        raise RuntimeError(f"下载不完整：CLIP 分词器 '{comp_name}' 缺少必需文件 '{prefix}{clip_req}'")
        elif comp_name.startswith("scheduler") or "scheduler" in comp_cls:
            if f"{prefix}scheduler_config.json" not in rels:
                raise RuntimeError(f"下载不完整：调度器组件 '{comp_name}' 缺少 '{prefix}scheduler_config.json'")
        elif (
            comp_name in _DIFFUSERS_WEIGHT_COMPONENTS
            or any(tok in comp_cls for tok in ("model", "unet", "transformer", "autoencoder", "encoder"))
        ):
            if f"{prefix}config.json" not in rels:
                raise RuntimeError(f"下载不完整：模型组件 '{comp_name}' 缺少必需配置文件 '{prefix}config.json'")
            if not any(_is_loadable_weight_rel(r, rt) for r in comp_files):
                raise RuntimeError(f"下载不完整：模型组件 '{comp_name}' 缺少可加载权重文件")


def cmd_download(args: argparse.Namespace) -> None:
    allowed_dst = args.allowed_dst_root or None
    dest = _assert_clean_path_within_root(Path(args.dest), allowed_dst, "目标目录")
    revisions_root = _assert_clean_path_within_root(dest / "revisions", allowed_dst, "Drive revisions 目录")
    if (dest / CURRENT_PTR_NAME).is_symlink():
        raise RuntimeError(f"禁止符号链接指针文件：{dest / CURRENT_PTR_NAME}")

    from huggingface_hub import snapshot_download

    revisions_root.mkdir(parents=True, exist_ok=True)

    token = None
    if args.hf_token_file:
        p = Path(args.hf_token_file)
        if p.is_file():
            try:
                token = p.read_text(encoding="utf-8").strip() or None
            finally:
                p.unlink(missing_ok=True)
    if not token:
        token = os.getenv("HF_TOKEN") or None

    revision_id = f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
    rev_dir = _assert_clean_path_within_root(revisions_root / revision_id, allowed_dst, "Drive 版本目录")
    rev_dir.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    stop_progress = threading.Event()

    def _scan_dir_progress(root: Path) -> tuple[int, int]:
        total = 0
        count = 0
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            dirnames[:] = [d for d in dirnames if d != ".cache"]
            if stop_progress.is_set():
                break
            for fname in filenames:
                if stop_progress.is_set():
                    break
                if fname.endswith((".lock", ".metadata")):
                    continue
                try:
                    st = os.lstat(os.path.join(dirpath, fname))
                except OSError:
                    continue
                if st.st_size > 0:
                    total += st.st_size
                    count += 1
        return total, count

    def _progress_worker() -> None:
        last_bytes = -1
        last_emit = start
        while not stop_progress.wait(5.0):
            cur_bytes, cur_files = _scan_dir_progress(rev_dir)
            if stop_progress.is_set():
                break
            now = time.perf_counter()
            elapsed_s = max(1.0, now - start)
            if cur_bytes != last_bytes or (now - last_emit) >= 15.0:
                last_bytes = cur_bytes
                last_emit = now
                gb = cur_bytes / (1024**3)
                speed_mb = (cur_bytes / (1024**2)) / elapsed_s
                print(
                    f"[progress] 已下载 {gb:.2f} GB（{cur_files} 个文件，平均 {speed_mb:.1f} MB/s，已耗时 {int(elapsed_s)}s）...",
                    file=sys.stderr,
                    flush=True,
                )

    allow_patterns = _parse_pattern_args(
        getattr(args, "allow_pattern", None),
        getattr(args, "allow_patterns_json", ""),
        "allow_patterns",
    )
    ignore_patterns = _parse_pattern_args(
        getattr(args, "ignore_pattern", None),
        getattr(args, "ignore_patterns_json", ""),
        "ignore_patterns",
    )

    progress_thread = threading.Thread(target=_progress_worker, daemon=True)
    publishing = False
    try:
        print(f"[drive_sync] downloading {args.repo_id} -> {rev_dir}", file=sys.stderr, flush=True)
        snapshot_kwargs: dict[str, Any] = {
            "repo_id": args.repo_id,
            "local_dir": str(rev_dir),
            "max_workers": args.workers,
        }
        if token:
            snapshot_kwargs["token"] = token
        if args.revision:
            snapshot_kwargs["revision"] = args.revision
        if allow_patterns:
            snapshot_kwargs["allow_patterns"] = allow_patterns
        if ignore_patterns:
            snapshot_kwargs["ignore_patterns"] = ignore_patterns

        progress_thread.start()
        try:
            snapshot_download(**snapshot_kwargs)
        finally:
            stop_progress.set()
            progress_thread.join(timeout=2.0)

        # Strip huggingface_hub's internal `.cache/huggingface/download/*.metadata` before inventorying so Drive stays clean.
        hf_local_cache = rev_dir / ".cache"
        if hf_local_cache.exists() and not hf_local_cache.is_symlink():
            shutil.rmtree(hf_local_cache, ignore_errors=True)

        print(
            "[progress] 权重下载完成，正在计算文件 SHA-256 校验清单并写入 Google Drive...",
            file=sys.stderr,
            flush=True,
        )
        inventory, total_bytes = build_inventory(rev_dir, workers=args.workers)
        if not inventory or total_bytes == 0:
            raise RuntimeError(f"下载完成但目录 {rev_dir} 为空，请检查仓库权限、过滤规则或 HF_TOKEN")
        _validate_downloaded_inventory(rev_dir, inventory, runtime=str(getattr(args, "runtime", "") or ""))

        elapsed = round(time.perf_counter() - start, 2)
        manifest = {
            "revision_id": revision_id,
            "model_key": args.model_key,
            "repo_id": args.repo_id,
            "revision": args.revision or "main",
            "file_count": len(inventory),
            "total_bytes": total_bytes,
            "size_gb": round(total_bytes / (1024**3), 2),
            "downloaded_at": datetime.now(UTC).isoformat(),
            "elapsed_sec": elapsed,
            "allow_patterns": allow_patterns,
            "ignore_patterns": ignore_patterns,
            "files": inventory,
        }
        _atomic_write_json(rev_dir / MANIFEST_NAME, manifest)
        # Atomic pointer publish: once we start swapping `current.json`, NEVER delete `rev_dir` on interrupt!
        publishing = True
        _atomic_write_json(
            dest / CURRENT_PTR_NAME,
            {
                "revision_id": revision_id,
                "repo_id": args.repo_id,
                "revision": args.revision or "main",
                "published_at": datetime.now(UTC).isoformat(),
            },
        )
    except BaseException:
        if not publishing:
            shutil.rmtree(rev_dir, ignore_errors=True)
        raise

    emit_json(
        {
            "ok": True,
            "dest": str(dest),
            "revision_dir": str(rev_dir),
            "manifest": {k: v for k, v in manifest.items() if k != "files"},
        }
    )


def _copy_verified_file(
    src_file: Path,
    dst_file: Path,
    dst_root: Path,
    expected_sha: str,
    expected_size: int,
    reuse_root: Path | None = None,
    rel_posix: str = "",
) -> tuple[bool, int]:
    # Ensure no parent component inside dst_root is a symlink and resolved target stays inside dst_root
    dst_root_res = dst_root.resolve()
    rel_parent = dst_file.parent.relative_to(dst_root)
    cur = dst_root_res
    for part in rel_parent.parts:
        cur = cur / part
        if cur.is_symlink():
            raise RuntimeError(f"目标写入路径包含符号链接：{cur}")
    dst_file.parent.mkdir(parents=True, exist_ok=True)
    if dst_file.is_symlink():
        raise RuntimeError(f"目标写入文件禁止为符号链接：{dst_file}")
    parent_resolved = dst_file.parent.resolve()
    if not parent_resolved.is_relative_to(dst_root_res):
        raise RuntimeError(f"目标写入路径越界：{parent_resolved} 不在 {dst_root} 内")

    # Optionally hardlink/copy from an already-verified previous NVMe staging if EVERY path component is clean
    # (no symlinks anywhere between reuse_root and prev_file) and size & SHA-256 match.
    if reuse_root is not None and rel_posix:
        reuse_root_res = reuse_root.resolve()
        prev_file = reuse_root_res / rel_posix
        prev_clean = True
        cur_prev = reuse_root_res
        for part in Path(rel_posix).parts:
            if part in ("", ".", ".."):
                prev_clean = False
                break
            cur_prev = cur_prev / part
            if cur_prev.is_symlink():
                prev_clean = False
                break
        if prev_clean:
            try:
                prev_resolved = prev_file.resolve()
                prev_clean = prev_resolved.is_relative_to(reuse_root_res)
            except OSError:
                prev_clean = False
        if (
            prev_clean
            and prev_file.is_file()
            and not prev_file.is_symlink()
            and prev_file.stat().st_size == expected_size
            and sha256_file(prev_file) == expected_sha
        ):
            try:
                os.link(prev_file, dst_file)
            except OSError:
                shutil.copyfile(prev_file, dst_file)
            return False, expected_size

    tmp = dst_file.with_name(f".tmp_{dst_file.name}_{uuid.uuid4().hex[:6]}")
    try:
        shutil.copyfile(src_file, tmp)
        actual_sha = sha256_file(tmp)
        if actual_sha != expected_sha:
            raise RuntimeError(f"文件同步校验失败（SHA-256 不一致）：{src_file}")
        os.replace(tmp, dst_file)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return True, expected_size


def _read_current_pointer_rev_id(base_dir: Path) -> str:
    ptr_file = base_dir / CURRENT_PTR_NAME
    if not ptr_file.is_file() or ptr_file.is_symlink():
        return ""
    try:
        ptr = json.loads(ptr_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    return str(ptr.get("revision_id", "")).strip() if isinstance(ptr, dict) else ""


def cmd_stage(args: argparse.Namespace) -> None:
    """Copy model/dataset/adapter from Drive to NVMe into an immutable staging dir and atomically swap symlink."""
    src_base = _assert_clean_path_within_root(Path(args.src), args.allowed_src_root or None, "源目录")
    dst_link = Path(args.dst)
    allowed_dst = args.allowed_dst_root or None
    if dst_link.name in ("", ".", "..") or "/" in dst_link.name:
        raise RuntimeError(f"目标目录名非法：{dst_link.name}")
    dst_parent = _assert_clean_path_within_root(dst_link.parent, allowed_dst, "目标父目录")
    dst_link = dst_parent / dst_link.name

    if not src_base.exists() or not src_base.is_dir():
        raise RuntimeError(f"云盘源目录不存在: {src_base}")

    for stage_attempt in range(2):
        initial_ptr_rev = _read_current_pointer_rev_id(src_base)
        active_rev_id = initial_ptr_rev
        try:
            src_dir, manifest = resolve_active_revision_dir(src_base)
            active_rev_id = str(manifest.get("revision_id") or "") or initial_ptr_rev
            if (args.expected_repo or args.expected_revision) and (
                not manifest or not isinstance(manifest.get("files"), dict) or not manifest["files"]
            ):
                raise RuntimeError(
                    f"Drive 缓存缺少有效的版本清单 ({MANIFEST_NAME})，无法验证预期 repo/revision，"
                    f"已拒绝同步未校验的目录：{src_dir}"
                )
            if args.expected_repo and manifest.get("repo_id") != args.expected_repo:
                raise RuntimeError(
                    f"缓存 repo_id 不匹配：云盘为 {manifest.get('repo_id')!r}，预期 {args.expected_repo!r}"
                )
            if args.expected_revision and manifest.get("revision") != args.expected_revision:
                raise RuntimeError(
                    f"缓存 revision 不匹配：云盘为 {manifest.get('revision')!r}，预期 {args.expected_revision!r}"
                )

            _stage_resolved_revision(src_dir, manifest, dst_link, dst_parent, allowed_dst, args)
            return
        except (FileNotFoundError, RuntimeError):
            if stage_attempt == 0:
                latest_ptr_rev = _read_current_pointer_rev_id(src_base)
                if latest_ptr_rev and (latest_ptr_rev != initial_ptr_rev or latest_ptr_rev != active_rev_id):
                    print(
                        f"[progress] 检测到云盘缓存已切换至新版本（{latest_ptr_rev}），正在自动重新同步...",
                        file=sys.stderr,
                        flush=True,
                    )
                    continue
            raise


def _stage_resolved_revision(
    src_dir: Path,
    manifest: dict[str, Any],
    dst_link: Path,
    dst_parent: Path,
    allowed_dst: str | None,
    args: argparse.Namespace,
) -> None:

    start = time.perf_counter()
    if not src_dir.is_dir():
        raise FileNotFoundError(f"云盘活跃版本目录已不存在: {src_dir}")
    print("[progress] 正在校验 Google Drive 缓存文件完整性...", file=sys.stderr, flush=True)
    live_inventory, total_bytes = build_inventory(src_dir, workers=args.workers)
    if not live_inventory:
        if not src_dir.is_dir():
            raise FileNotFoundError(f"云盘活跃版本目录在扫描期间已切换/删除: {src_dir}")
        raise RuntimeError(f"云盘源目录为空: {src_dir}")

    # Strict manifest integrity check: if manifest lists files, live Drive files MUST match 100%!
    if manifest and isinstance(manifest.get("files"), dict):
        expected_files = manifest["files"]
        missing = sorted(set(expected_files.keys()) - set(live_inventory.keys()))
        extra = sorted(set(live_inventory.keys()) - set(expected_files.keys()))
        if missing:
            if not src_dir.is_dir():
                raise FileNotFoundError(f"云盘活跃版本目录已移除：{src_dir}")
            raise RuntimeError(f"Drive 缓存不完整，缺少 manifest 记录的文件：{missing[:5]}")
        if extra:
            raise RuntimeError(f"Drive 缓存存在未记录的多余文件，请重新下载：{extra[:5]}")
        for rel, exp in expected_files.items():
            cur = live_inventory[rel]
            if int(cur["size"]) != int(exp["size"]) or cur["sha256"] != exp["sha256"]:
                raise RuntimeError(
                    f"Drive 缓存文件完整性校验失败（文件已被篡改或损坏）：{rel} "
                    f"(expected sha256={exp['sha256'][:12]}, actual={cur['sha256'][:12]})"
                )

    # Stage into a brand-new immutable directory under <dst_parent>/.revs/<name>_<uuid>
    dst_parent.mkdir(parents=True, exist_ok=True)
    revs_dir = _assert_clean_path_within_root(dst_parent / ".revs", allowed_dst, "NVMe .revs 目录")
    revs_dir.mkdir(parents=True, exist_ok=True)
    new_stage_dir = _assert_clean_path_within_root(
        revs_dir / f"{dst_link.name}_{uuid.uuid4().hex[:10]}", allowed_dst, "NVMe staging 目录"
    )
    new_stage_dir.mkdir(parents=True, exist_ok=True)

    prev_resolved: Path | None = None
    if dst_link.is_symlink() or dst_link.is_dir():
        try:
            cand = dst_link.resolve()
            if cand.is_dir() and cand.is_relative_to(dst_parent.resolve()):
                prev_resolved = cand
        except OSError:
            prev_resolved = None

    copied_files = 0
    skipped_files = 0
    done_bytes = 0
    last_stage_emit = time.perf_counter()
    migrated_legacy_bak: Path | None = None
    tmp_link: Path | None = None
    print(
        f"[progress] 校验通过（{total_bytes / (1024**3):.2f} GB，共 {len(live_inventory)} 个文件），正在并行拷贝到本地 NVMe...",
        file=sys.stderr,
        flush=True,
    )
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = [
                pool.submit(
                    _copy_verified_file,
                    src_dir / rel,
                    new_stage_dir / rel,
                    new_stage_dir,
                    str(meta["sha256"]),
                    int(meta["size"]),
                    prev_resolved,
                    rel,
                )
                for rel, meta in live_inventory.items()
            ]
            for fut in concurrent.futures.as_completed(futures):
                copied, fbytes = fut.result()
                done_bytes += fbytes
                if copied:
                    copied_files += 1
                else:
                    skipped_files += 1
                now = time.perf_counter()
                if (now - last_stage_emit) >= 5.0:
                    last_stage_emit = now
                    pct = (done_bytes * 100.0 / total_bytes) if total_bytes > 0 else 100.0
                    print(
                        f"[progress] NVMe 同步中：{done_bytes / (1024**3):.2f}/{total_bytes / (1024**3):.2f} GB（{pct:.0f}%，{copied_files + skipped_files}/{len(live_inventory)} 文件）...",
                        file=sys.stderr,
                        flush=True,
                    )

        # Write verified manifest reflecting the exact staged files
        staged_manifest = dict(manifest) if manifest else {}
        staged_manifest["files"] = live_inventory
        staged_manifest["file_count"] = len(live_inventory)
        staged_manifest["total_bytes"] = total_bytes
        _atomic_write_json(new_stage_dir / MANIFEST_NAME, staged_manifest)

        # Atomic symlink swap: readers NEVER see a missing or half-written directory!
        if dst_link.exists() and not dst_link.is_symlink():
            # Legacy flat directory -> move aside before placing atomic symlink (restored on failure!)
            legacy_bak = revs_dir / f".legacy_{dst_link.name}_{uuid.uuid4().hex[:8]}"
            os.replace(dst_link, legacy_bak)
            migrated_legacy_bak = legacy_bak
            prev_resolved = legacy_bak

        tmp_link = dst_parent / f".tmp_link_{dst_link.name}_{uuid.uuid4().hex[:8]}"
        os.symlink(str(new_stage_dir), str(tmp_link))
        os.replace(tmp_link, dst_link)
        migrated_legacy_bak = None
        tmp_link = None
    except BaseException as publish_exc:
        if tmp_link is not None:
            tmp_link.unlink(missing_ok=True)
        restore_err: OSError | None = None
        if (
            migrated_legacy_bak is not None
            and migrated_legacy_bak.exists()
            and not dst_link.exists()
            and not dst_link.is_symlink()
        ):
            try:
                os.replace(migrated_legacy_bak, dst_link)
            except OSError as exc:
                restore_err = exc
        shutil.rmtree(new_stage_dir, ignore_errors=True)
        if restore_err is not None:
            raise RuntimeError(
                f"发布新缓存失败（{publish_exc}），且恢复旧目录至 {dst_link} 也失败（{restore_err}）；"
                f"旧目录完整保留在备份路径：{migrated_legacy_bak}"
            ) from publish_exc
        raise

    # Clean up previous staged revision ONLY if it is a direct child of `.revs` belonging to THIS exact model/target name!
    revs_resolved = revs_dir.resolve()
    if (
        prev_resolved is not None
        and prev_resolved != new_stage_dir
        and prev_resolved.parent == revs_resolved
        and (
            prev_resolved.name.startswith(f"{dst_link.name}_")
            or prev_resolved.name.startswith(f".legacy_{dst_link.name}_")
        )
    ):
        shutil.rmtree(prev_resolved, ignore_errors=True)

    elapsed = round(time.perf_counter() - start, 2)
    speed_mb_s = round((total_bytes / (1024**2)) / max(elapsed, 0.01), 1)
    emit_json(
        {
            "ok": True,
            "src": str(src_dir),
            "dst": str(dst_link),
            "staged_dir": str(new_stage_dir),
            "copied_files": copied_files,
            "skipped_files": skipped_files,
            "total_bytes": total_bytes,
            "size_gb": round(total_bytes / (1024**3), 2),
            "elapsed_sec": elapsed,
            "speed_mb_s": speed_mb_s,
        }
    )


def _dir_stats_safe(root: Path, *, raise_on_error: bool = False) -> tuple[int, int]:
    count = 0
    total_bytes = 0
    if not root.exists():
        return 0, 0
    walk_errors: list[OSError] = []

    def _on_walk_error(exc: OSError) -> None:
        walk_errors.append(exc)

    for dirpath, _dirnames, filenames in os.walk(root, followlinks=False, onerror=_on_walk_error):
        if walk_errors and raise_on_error:
            raise walk_errors[0]
        for fname in filenames:
            if fname in (MANIFEST_NAME, CURRENT_PTR_NAME):
                continue
            p = Path(dirpath) / fname
            if p.is_symlink():
                continue
            try:
                total_bytes += p.stat().st_size
                count += 1
            except OSError:
                if raise_on_error:
                    raise
    if walk_errors and raise_on_error:
        raise walk_errors[0]
    return count, total_bytes


def cmd_scan(args: argparse.Namespace) -> None:
    drive_root = Path(args.drive_root)
    nvme_root = Path(args.nvme_root) if args.nvme_root else None

    models_info: list[dict[str, Any]] = []
    partial_error = False
    models_dir = drive_root / "models"
    if models_dir.is_dir():
        for entry in sorted(models_dir.iterdir()):
            if not entry.is_dir() or entry.name.startswith("."):
                continue
            status = "missing"
            scan_error: str | None = None
            try:
                rev_dir, manifest = resolve_active_revision_dir(entry)
                count, total_bytes = _dir_stats_safe(rev_dir, raise_on_error=True)
                ready = bool(manifest and isinstance(manifest.get("files"), dict) and len(manifest["files"]) > 0 and count > 0)
                status = "ready" if ready else "missing"
            except Exception as exc:  # noqa: BLE001
                manifest = {}
                count, total_bytes = 0, 0
                ready = False
                status = "error"
                scan_error = str(exc)
                partial_error = True
            staged = bool(nvme_root and (nvme_root / "models" / entry.name).exists())
            models_info.append(
                {
                    "key": entry.name,
                    "drive_path": str(entry),
                    "ready": ready,
                    "status": status,
                    "scan_error": scan_error,
                    "revision_id": manifest.get("revision_id"),
                    "revision": manifest.get("revision"),
                    "file_count": count,
                    "size_gb": round(total_bytes / (1024**3), 2),
                    "repo_id": manifest.get("repo_id"),
                    "downloaded_at": manifest.get("downloaded_at"),
                    "staged_on_nvme": staged,
                }
            )

    datasets_info: list[dict[str, Any]] = []
    datasets_dir = drive_root / "datasets"
    if datasets_dir.is_dir():
        for entry in sorted(datasets_dir.iterdir()):
            if entry.name.startswith("."):
                continue
            if entry.is_dir():
                count, total_bytes = _dir_stats_safe(entry)
                datasets_info.append(
                    {
                        "name": entry.name,
                        "drive_path": str(entry),
                        "kind": "directory",
                        "file_count": count,
                        "size_mb": round(total_bytes / (1024**2), 2),
                    }
                )
            elif entry.is_file():
                datasets_info.append(
                    {
                        "name": entry.name,
                        "drive_path": str(entry),
                        "kind": "file",
                        "file_count": 1,
                        "size_mb": round(entry.stat().st_size / (1024**2), 2),
                    }
                )

    checkpoints_info: list[dict[str, Any]] = []
    ckpts_dir = drive_root / "checkpoints"
    if ckpts_dir.is_dir():
        for entry in sorted(ckpts_dir.iterdir()):
            if not entry.is_dir() or entry.name.startswith("."):
                continue
            meta_file = entry / "adapter_meta.json"
            meta: dict[str, Any] = {}
            if meta_file.is_file():
                try:
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                except ValueError:
                    meta = {}
            count, total_bytes = _dir_stats_safe(entry)
            checkpoints_info.append(
                {
                    "job_id": entry.name,
                    "drive_path": str(entry),
                    "file_count": count,
                    "size_mb": round(total_bytes / (1024**2), 2),
                    "meta": meta,
                }
            )

    emit_json(
        {
            "ok": True,
            "drive_root": str(drive_root),
            "drive_exists": drive_root.parent.exists(),
            "partial_error": partial_error,
            "models": models_info,
            "datasets": datasets_info,
            "checkpoints": checkpoints_info,
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab Studio remote Drive sync & NVMe staging helper")
    sub = parser.add_subparsers(dest="command", required=True)

    p_chk = sub.add_parser("check-cache")
    p_chk.add_argument("--dir", required=True)
    p_chk.add_argument("--allowed-root", default="")
    p_chk.add_argument("--expected-repo", default="")
    p_chk.add_argument("--expected-revision", default="")
    p_chk.set_defaults(func=cmd_check_cache)

    p_dl = sub.add_parser("download")
    p_dl.add_argument("--repo-id", required=True)
    p_dl.add_argument("--model-key", required=True)
    p_dl.add_argument("--dest", required=True)
    p_dl.add_argument("--allowed-dst-root", default="")
    p_dl.add_argument("--revision", default="")
    p_dl.add_argument("--hf-token-file", default="")
    p_dl.add_argument("--workers", type=int, default=8)
    p_dl.add_argument("--allow-pattern", action="append", default=[])
    p_dl.add_argument("--ignore-pattern", action="append", default=[])
    p_dl.add_argument("--allow-patterns-json", default="")
    p_dl.add_argument("--ignore-patterns-json", default="")
    p_dl.add_argument("--runtime", default="")
    p_dl.set_defaults(func=cmd_download)

    p_st = sub.add_parser("stage")
    p_st.add_argument("--src", required=True)
    p_st.add_argument("--dst", required=True)
    p_st.add_argument("--allowed-src-root", default="")
    p_st.add_argument("--allowed-dst-root", default="")
    p_st.add_argument("--expected-repo", default="")
    p_st.add_argument("--expected-revision", default="")
    p_st.add_argument("--workers", type=int, default=8)
    p_st.set_defaults(func=cmd_stage)

    p_sc = sub.add_parser("scan")
    p_sc.add_argument("--drive-root", required=True)
    p_sc.add_argument("--nvme-root", default="/content/workstation")
    p_sc.set_defaults(func=cmd_scan)

    args = parser.parse_args()
    try:
        args.func(args)
    except Exception as exc:  # noqa: BLE001
        emit_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        sys.exit(1)


if __name__ == "__main__":
    main()
