"""Fast, zero-VM Google Drive cache scanner and persistent local snapshot store."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import stat
import time
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from colab_studio.locking import atomic_write_text, file_lock
from colab_studio.registry import filter_repo_paths

DRIVE_API_FILES_URL = "https://www.googleapis.com/drive/v3/files"
DRIVE_API_UPLOAD_URL = "https://www.googleapis.com/upload/drive/v3/files"
FOLDER_MIME = "application/vnd.google-apps.folder"
MANIFEST_NAME = ".cws_manifest.json"
CURRENT_PTR_NAME = "current.json"
MAX_DRIVE_PAGES = 50
_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")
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
_MAX_DIRECT_HASH_BYTES = 16 * 1024 * 1024
_COMPONENT_ESSENTIAL_FILES = (
    "config.json",
    "scheduler_config.json",
    "preprocessor_config.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.json",
    "tokenizer.model",
    "spiece.model",
    "sentencepiece.bpe.model",
    "spiece.vocab",
    "chat_template.jinja",
)


def _escape_drive_q(value: str) -> str:
    return value.replace("\\", "\\\\").replace("'", "\\'")


def _is_safe_regular_file(path: Path) -> bool:
    """Return True iff `path` exists as a regular file and is NOT a symlink."""
    try:
        st = os.lstat(path)
    except OSError:
        return False
    return not stat.S_ISLNK(st.st_mode) and stat.S_ISREG(st.st_mode)


def _as_str_or_none(val: Any) -> str | None:
    return val if isinstance(val, str) else None


def _as_float_or_none(val: Any) -> float | None:
    if isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return float(val)
    return None


def _as_int_or_none(val: Any) -> int | None:
    if isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    return None


def _sanitize_model_entry(item: Any) -> dict[str, Any] | None:
    if not isinstance(item, dict):
        return None
    key = _as_str_or_none(item.get("key"))
    if not key:
        return None
    ready = bool(item.get("ready"))
    status = _as_str_or_none(item.get("status"))
    if status not in ("ready", "missing", "mismatch", "error"):
        status = "ready" if ready else "missing"
    return {
        "key": key,
        "drive_path": _as_str_or_none(item.get("drive_path")) or "",
        "ready": ready,
        "status": status,
        "reason": _as_str_or_none(item.get("reason")),
        "scan_error": _as_str_or_none(item.get("scan_error")),
        "stale": bool(item.get("stale", False)),
        "revision_id": _as_str_or_none(item.get("revision_id")),
        "revision": _as_str_or_none(item.get("revision")),
        "file_count": _as_int_or_none(item.get("file_count")) or 0,
        "size_gb": _as_float_or_none(item.get("size_gb")) or 0.0,
        "repo_id": _as_str_or_none(item.get("repo_id")),
        "downloaded_at": _as_str_or_none(item.get("downloaded_at")),
        "staged_on_nvme": bool(item.get("staged_on_nvme", False)),
        "upserted_version": _as_int_or_none(item.get("upserted_version")) or 0,
    }


def _sanitize_dataset_entry(item: Any) -> dict[str, Any] | None:
    if not isinstance(item, dict):
        return None
    name = _as_str_or_none(item.get("name"))
    if not name:
        return None
    return {
        "name": name,
        "drive_path": _as_str_or_none(item.get("drive_path")) or "",
        "kind": _as_str_or_none(item.get("kind")) or "directory",
        "file_count": _as_int_or_none(item.get("file_count")),
        "size_mb": _as_float_or_none(item.get("size_mb")),
        "upserted_version": _as_int_or_none(item.get("upserted_version")) or 0,
    }


def _sanitize_checkpoint_entry(item: Any) -> dict[str, Any] | None:
    if not isinstance(item, dict):
        return None
    job_id = _as_str_or_none(item.get("job_id"))
    if not job_id:
        return None
    return {
        "job_id": job_id,
        "drive_path": _as_str_or_none(item.get("drive_path")) or "",
        "size_mb": _as_float_or_none(item.get("size_mb")),
        "modified_time": _as_str_or_none(item.get("modified_time")),
    }


def match_cached_model_entry(
    entry: dict[str, Any] | None,
    *,
    expected_repo: str = "",
    expected_revision: str = "",
) -> tuple[str, str | None]:
    """Evaluate a cached Drive model entry dynamically against current model spec (repo_id + revision)."""
    if not isinstance(entry, dict):
        return "missing", None
    raw_status = entry.get("status")
    if raw_status == "error":
        return "unknown", _as_str_or_none(entry.get("scan_error"))
    # Re-evaluate against current repo_id/revision dynamically whenever a valid manifest existed on Drive
    # (so reverting config from v2 back to v1 immediately restores `ready` without needing a rescan!).
    has_valid_manifest = bool(entry.get("ready") or raw_status == "mismatch")
    if not has_valid_manifest:
        return "missing", _as_str_or_none(entry.get("reason"))
    cached_repo = _as_str_or_none(entry.get("repo_id"))
    if expected_repo and cached_repo and cached_repo != expected_repo:
        return "mismatch", f"repo_mismatch: cached={cached_repo!r} expected={expected_repo!r}"
    if expected_repo and not cached_repo:
        return "mismatch", f"repo_missing_in_manifest: expected={expected_repo!r}"
    cached_rev = _as_str_or_none(entry.get("revision"))
    if expected_revision and cached_rev != expected_revision:
        return "mismatch", f"revision_mismatch: cached={cached_rev!r} expected={expected_revision!r}"
    return "ready", None


class DriveCacheStore:
    """Thread/process-safe persistent snapshot of Google Drive models, datasets, and checkpoints."""

    def __init__(self, state_dir: Path) -> None:
        self.file_path = state_dir / "drive_cache.json"
        self._lock_path = state_dir / ".drive_cache.json.lock"

    def _default_snapshot(self) -> dict[str, Any]:
        return {
            "scanned": False,
            "full_scan": False,
            "scanned_at": None,
            "source": None,
            "drive_exists": None,
            "drive_root": None,
            "account_fingerprint": None,
            "version": 0,
            "next_scan_seq": 0,
            "last_full_scan_seq": 0,
            "last_full_scan_version": 0,
            "partial_error": False,
            "truncated": False,
            "models": [],
            "datasets": [],
            "checkpoints": [],
        }

    def _assert_safe_lock_path(self) -> None:
        if self._lock_path.is_symlink():
            raise OSError(f"拒绝使用符号链接锁文件：{self._lock_path}")

    def _load_unlocked(self) -> dict[str, Any]:
        if not _is_safe_regular_file(self.file_path):
            return self._default_snapshot()
        try:
            data = json.loads(self.file_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return self._default_snapshot()
        if not isinstance(data, dict):
            return self._default_snapshot()

        raw_models = data.get("models")
        raw_datasets = data.get("datasets")
        raw_checkpoints = data.get("checkpoints")
        models = (
            [m for m in (_sanitize_model_entry(x) for x in raw_models) if m is not None]
            if isinstance(raw_models, list)
            else []
        )
        datasets = (
            [d for d in (_sanitize_dataset_entry(x) for x in raw_datasets) if d is not None]
            if isinstance(raw_datasets, list)
            else []
        )
        checkpoints = (
            [c for c in (_sanitize_checkpoint_entry(x) for x in raw_checkpoints) if c is not None]
            if isinstance(raw_checkpoints, list)
            else []
        )
        return {
            "scanned": bool(data.get("scanned", False)),
            "full_scan": bool(data.get("full_scan", False)),
            "scanned_at": _as_str_or_none(data.get("scanned_at")),
            "source": _as_str_or_none(data.get("source")),
            "drive_exists": data.get("drive_exists") if isinstance(data.get("drive_exists"), bool) else None,
            "drive_root": _as_str_or_none(data.get("drive_root")),
            "account_fingerprint": _as_str_or_none(data.get("account_fingerprint")),
            "version": _as_int_or_none(data.get("version")) or 0,
            "next_scan_seq": _as_int_or_none(data.get("next_scan_seq")) or 0,
            "last_full_scan_seq": _as_int_or_none(data.get("last_full_scan_seq")) or 0,
            "last_full_scan_version": _as_int_or_none(data.get("last_full_scan_version")) or 0,
            "partial_error": bool(data.get("partial_error", False)),
            "truncated": bool(data.get("truncated", False)),
            "models": models,
            "datasets": datasets,
            "checkpoints": checkpoints,
        }

    def _matches_scope(
        self,
        snap: dict[str, Any],
        *,
        expected_drive_root: str | None = None,
        expected_account_fingerprint: str | None = None,
    ) -> bool:
        if expected_account_fingerprint == "":
            return False
        if expected_drive_root and snap.get("drive_root") and snap["drive_root"] != expected_drive_root:
            return False
        if expected_drive_root and snap.get("scanned") and not snap.get("drive_root"):
            return False
        return not (
            expected_account_fingerprint is not None
            and snap.get("account_fingerprint") != expected_account_fingerprint
        )

    def current_version(self) -> int:
        self._assert_safe_lock_path()
        with file_lock(self._lock_path):
            return int(self._load_unlocked().get("version") or 0)

    def begin_full_scan(self) -> tuple[int, int]:
        """Atomically allocate a strictly increasing scan sequence number and return `(scan_seq, base_version)`."""
        self._assert_safe_lock_path()
        with file_lock(self._lock_path):
            cur = self._load_unlocked()
            next_seq = max(int(cur.get("next_scan_seq") or 0), int(cur.get("last_full_scan_seq") or 0)) + 1
            cur["next_scan_seq"] = next_seq
            atomic_write_text(self.file_path, json.dumps(cur, ensure_ascii=False, indent=2))
            return next_seq, int(cur.get("version") or 0)

    def load(
        self,
        *,
        expected_drive_root: str | None = None,
        expected_account_fingerprint: str | None = None,
    ) -> dict[str, Any]:
        self._assert_safe_lock_path()
        with file_lock(self._lock_path):
            snap = self._load_unlocked()
        if not self._matches_scope(
            snap,
            expected_drive_root=expected_drive_root,
            expected_account_fingerprint=expected_account_fingerprint,
        ):
            return self._default_snapshot()
        return snap

    def save(
        self,
        scan_result: dict[str, Any],
        *,
        source: str = "drive_api",
        base_version: int | None = None,
        scan_seq: int | None = None,
        account_fingerprint: str | None = None,
        full_scan: bool = True,
    ) -> dict[str, Any]:
        self._assert_safe_lock_path()
        target_root = _as_str_or_none(scan_result.get("drive_root"))
        target_acct = account_fingerprint if account_fingerprint is not None else _as_str_or_none(
            scan_result.get("account_fingerprint")
        )
        in_models = scan_result.get("models")
        in_datasets = scan_result.get("datasets")
        in_checkpoints = scan_result.get("checkpoints")
        raw_models = (
            [m for m in (_sanitize_model_entry(x) for x in in_models) if m is not None]
            if isinstance(in_models, list)
            else []
        )
        raw_datasets = (
            [d for d in (_sanitize_dataset_entry(x) for x in in_datasets) if d is not None]
            if isinstance(in_datasets, list)
            else []
        )
        raw_checkpoints = (
            [c for c in (_sanitize_checkpoint_entry(x) for x in in_checkpoints) if c is not None]
            if isinstance(in_checkpoints, list)
            else []
        )

        with file_lock(self._lock_path):
            cur = self._load_unlocked()
            same_scope = self._matches_scope(
                cur,
                expected_drive_root=target_root,
                expected_account_fingerprint=target_acct,
            )
            cur_version = int(cur.get("version") or 0)
            cur_last_seq = int(cur.get("last_full_scan_seq") or 0)
            # M3: Compare scan start sequence globally across accounts sharing this file so an older scan
            # from Account A can NEVER overwrite a newer scan committed by Account B — AND never leak B's
            # data back to A's caller!
            if scan_seq is not None and scan_seq < cur_last_seq:
                if same_scope:
                    return cur
                truncated_in = bool(scan_result.get("truncated", False))
                partial_in = bool(scan_result.get("partial_error", False)) or truncated_in
                return {
                    "scanned": True,
                    "full_scan": bool(full_scan and not partial_in and not truncated_in),
                    "scanned_at": _as_str_or_none(scan_result.get("scanned_at")) or datetime.now(UTC).isoformat(),
                    "source": _as_str_or_none(scan_result.get("source")) or source,
                    "drive_exists": bool(scan_result.get("drive_exists", True)),
                    "drive_root": target_root,
                    "account_fingerprint": target_acct,
                    "version": cur_version,
                    "next_scan_seq": int(cur.get("next_scan_seq") or 0),
                    "last_full_scan_seq": cur_last_seq,
                    "last_full_scan_version": int(cur.get("last_full_scan_version") or 0),
                    "partial_error": partial_in,
                    "truncated": truncated_in,
                    "models": sorted(raw_models, key=lambda m: str(m.get("key") or "")),
                    "datasets": sorted(raw_datasets, key=lambda d: str(d.get("name") or "")),
                    "checkpoints": sorted(raw_checkpoints, key=lambda c: str(c.get("job_id") or "")),
                }
            if same_scope and scan_seq is None and base_version is not None and int(cur.get("last_full_scan_version") or 0) > base_version:
                return cur

            cur_models_by_key = {m["key"]: m for m in (cur.get("models") or [])} if same_scope else {}
            cur_datasets_by_name = {d["name"]: d for d in (cur.get("datasets") or [])} if same_scope else {}

            merged_models_map: dict[str, dict[str, Any]] = {}
            truncated = bool(scan_result.get("truncated", False))
            partial_error = bool(scan_result.get("partial_error", False)) or truncated
            for item in raw_models:
                key = item["key"]
                prev = cur_models_by_key.get(key)
                # Preserve last known ready entry when a transient per-model Drive read error occurs.
                if item.get("status") == "error":
                    partial_error = True
                    if prev and prev.get("ready"):
                        preserved = {**prev, "stale": True, "scan_error": item.get("scan_error")}
                        merged_models_map[key] = preserved
                        continue
                merged_models_map[key] = item

            # Merge any newer concurrent download/upload upserts that landed after this scan started.
            if same_scope and base_version is not None and cur_version > base_version:
                for key, prev in cur_models_by_key.items():
                    if int(prev.get("upserted_version") or 0) > base_version:
                        incoming = merged_models_map.get(key)
                        if incoming is None or not incoming.get("ready") or (
                            (prev.get("downloaded_at") or "") >= (incoming.get("downloaded_at") or "")
                        ):
                            merged_models_map[key] = prev

            merged_datasets_map = {d["name"]: d for d in raw_datasets}
            if same_scope and base_version is not None and cur_version > base_version:
                for name, prev in cur_datasets_by_name.items():
                    if int(prev.get("upserted_version") or 0) > base_version and name not in merged_datasets_map:
                        merged_datasets_map[name] = prev

            next_version = cur_version + 1
            is_complete_full_scan = bool(full_scan and not partial_error and not truncated)
            effective_seq = scan_seq if scan_seq is not None else max(int(cur.get("next_scan_seq") or 0), cur_last_seq) + 1
            # Always advance `last_full_scan_seq` on every accepted scan (even with partial_error=True) so an older
            # scan from another account cannot overwrite a newer partial scan; `full_scan` separately tracks completeness.
            payload = {
                "scanned": True,
                "full_scan": is_complete_full_scan,
                "scanned_at": _as_str_or_none(scan_result.get("scanned_at")) or datetime.now(UTC).isoformat(),
                "source": _as_str_or_none(scan_result.get("source")) or source,
                "drive_exists": bool(scan_result.get("drive_exists", True)),
                "drive_root": target_root,
                "account_fingerprint": target_acct,
                "version": next_version,
                "next_scan_seq": max(int(cur.get("next_scan_seq") or 0), effective_seq),
                "last_full_scan_seq": max(cur_last_seq, effective_seq),
                "last_full_scan_version": next_version if full_scan else int(cur.get("last_full_scan_version") or 0),
                "partial_error": partial_error,
                "truncated": truncated,
                "models": sorted(merged_models_map.values(), key=lambda m: str(m.get("key") or "")),
                "datasets": sorted(merged_datasets_map.values(), key=lambda d: str(d.get("name") or "")),
                "checkpoints": sorted(raw_checkpoints, key=lambda c: str(c.get("job_id") or "")),
            }
            atomic_write_text(self.file_path, json.dumps(payload, ensure_ascii=False, indent=2))
            return payload

    def upsert_model(
        self,
        *,
        model_key: str,
        repo_id: str,
        drive_path: str,
        manifest: dict[str, Any] | None,
        drive_root: str | None = None,
        account_fingerprint: str | None = None,
    ) -> dict[str, Any]:
        """Immediately record a newly downloaded model so the UI reflects it without waiting for a rescan."""
        self._assert_safe_lock_path()
        mf = manifest if isinstance(manifest, dict) else {}
        files_map = mf.get("files")
        file_count = len(files_map) if isinstance(files_map, dict) else (_as_int_or_none(mf.get("file_count")) or 0)
        size_gb = _as_float_or_none(mf.get("size_gb"))
        if size_gb is None and isinstance(mf.get("total_bytes"), (int, float)):
            size_gb = round(float(mf["total_bytes"]) / (1024**3), 2)

        with file_lock(self._lock_path):
            cur = self._load_unlocked()
            next_version = int(cur.get("version") or 0) + 1
            if not self._matches_scope(
                cur,
                expected_drive_root=drive_root,
                expected_account_fingerprint=account_fingerprint,
            ):
                cur = self._default_snapshot()
            entry = {
                "key": model_key,
                "drive_path": drive_path,
                "ready": True,
                "status": "ready",
                "reason": None,
                "scan_error": None,
                "stale": False,
                "revision_id": _as_str_or_none(mf.get("revision_id")),
                "revision": _as_str_or_none(mf.get("revision")) or "main",
                "file_count": file_count,
                "size_gb": size_gb if size_gb is not None else 0.0,
                "repo_id": _as_str_or_none(mf.get("repo_id")) or repo_id,
                "downloaded_at": _as_str_or_none(mf.get("downloaded_at")) or datetime.now(UTC).isoformat(),
                "staged_on_nvme": False,
                "upserted_version": next_version,
            }
            models = [m for m in (cur.get("models") or []) if m.get("key") != model_key]
            models.append(entry)
            models.sort(key=lambda m: str(m.get("key") or ""))
            cur["scanned"] = True
            cur["scanned_at"] = datetime.now(UTC).isoformat()
            cur["source"] = cur.get("source") or "download"
            cur["drive_exists"] = True
            if drive_root:
                cur["drive_root"] = drive_root
            if account_fingerprint is not None:
                cur["account_fingerprint"] = account_fingerprint
            cur["version"] = next_version
            cur["models"] = models
            atomic_write_text(self.file_path, json.dumps(cur, ensure_ascii=False, indent=2))
            return cur

    def upsert_dataset(
        self,
        *,
        name: str,
        drive_path: str,
        drive_root: str | None = None,
        account_fingerprint: str | None = None,
    ) -> dict[str, Any]:
        self._assert_safe_lock_path()
        with file_lock(self._lock_path):
            cur = self._load_unlocked()
            next_version = int(cur.get("version") or 0) + 1
            if not self._matches_scope(
                cur,
                expected_drive_root=drive_root,
                expected_account_fingerprint=account_fingerprint,
            ):
                cur = self._default_snapshot()
            datasets = [d for d in (cur.get("datasets") or []) if d.get("name") != name]
            datasets.append(
                {
                    "name": name,
                    "drive_path": drive_path,
                    "kind": "directory",
                    "file_count": None,
                    "size_mb": None,
                    "upserted_version": next_version,
                }
            )
            datasets.sort(key=lambda d: str(d.get("name") or ""))
            cur["scanned"] = True
            cur["scanned_at"] = datetime.now(UTC).isoformat()
            cur["drive_exists"] = True
            if drive_root:
                cur["drive_root"] = drive_root
            if account_fingerprint is not None:
                cur["account_fingerprint"] = account_fingerprint
            cur["version"] = next_version
            cur["datasets"] = datasets
            atomic_write_text(self.file_path, json.dumps(cur, ensure_ascii=False, indent=2))
            return cur


def _request_with_retry(client: httpx.Client, url: str, params: dict[str, Any]) -> httpx.Response:
    last_exc: Exception | None = None
    for attempt in range(2):
        try:
            resp = client.get(url, params=params)
            resp.raise_for_status()
            return resp
        except (httpx.TransportError, httpx.HTTPStatusError) as exc:
            last_exc = exc
            if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code < 500:
                raise
            if attempt == 0:
                time.sleep(0.35)
    assert last_exc is not None
    raise last_exc


def scan_drive_via_api(
    access_token: str,
    drive_root_name: str,
    *,
    expected_models: dict[str, tuple[str, str]] | None = None,
    account_fingerprint: str | None = None,
    timeout: float = 15.0,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    """Inspect `<drive_root_name>/{models,datasets,checkpoints}` directly via Google Drive REST API v3 (0 CCU, no VM)."""
    headers = {"Authorization": f"Bearer {access_token}"}
    with httpx.Client(headers=headers, timeout=timeout, transport=transport) as client:
        truncated = False

        def list_files(q: str) -> list[dict[str, Any]]:
            nonlocal truncated
            results: list[dict[str, Any]] = []
            page_token: str | None = None
            for page_idx in range(MAX_DRIVE_PAGES):
                params: dict[str, Any] = {
                    "q": q,
                    "fields": "nextPageToken,files(id,name,mimeType,size,modifiedTime)",
                    "pageSize": 200,
                    "supportsAllDrives": "false",
                }
                if page_token:
                    params["pageToken"] = page_token
                resp = _request_with_retry(client, DRIVE_API_FILES_URL, params)
                data = resp.json()
                if not isinstance(data, dict):
                    break
                files = data.get("files") or []
                results.extend(f for f in files if isinstance(f, dict))
                next_tok = data.get("nextPageToken")
                if not isinstance(next_tok, str) or not next_tok:
                    break
                if page_idx + 1 >= MAX_DRIVE_PAGES:
                    truncated = True
                    break
                page_token = next_tok
            return results

        def read_json_file(file_id: str) -> dict[str, Any]:
            resp = _request_with_retry(client, f"{DRIVE_API_FILES_URL}/{file_id}", {"alt": "media"})
            parsed = resp.json()
            return parsed if isinstance(parsed, dict) else {}

        safe_root = _escape_drive_q(drive_root_name)
        roots = list_files(
            f"name = '{safe_root}' and 'root' in parents and mimeType = '{FOLDER_MIME}' and trashed = false"
        )
        if not roots:
            return {
                "ok": True,
                "source": "drive_api",
                "drive_root": f"MyDrive/{drive_root_name}",
                "account_fingerprint": account_fingerprint,
                "drive_exists": True,
                "partial_error": False,
                "scanned_at": datetime.now(UTC).isoformat(),
                "models": [],
                "datasets": [],
                "checkpoints": [],
            }

        studio_id = str(roots[0]["id"])
        subfolders = {
            str(item["name"]): str(item["id"])
            for item in list_files(f"'{studio_id}' in parents and mimeType = '{FOLDER_MIME}' and trashed = false")
            if item.get("name") and item.get("id")
        }

        models_info: list[dict[str, Any]] = []
        partial_error = False
        if "models" in subfolders:
            model_dirs = sorted(
                list_files(f"'{subfolders['models']}' in parents and mimeType = '{FOLDER_MIME}' and trashed = false"),
                key=lambda item: str(item.get("name", "")),
            )
            for entry in model_dirs:
                key = str(entry.get("name", ""))
                if not key or key.startswith("."):
                    continue
                entry_id = str(entry["id"])
                manifest: dict[str, Any] = {}
                ready = False
                status = "missing"
                reason: str | None = None
                scan_error: str | None = None
                file_count = 0

                try:
                    children = list_files(f"'{entry_id}' in parents and trashed = false")
                    by_name = {str(c.get("name", "")): c for c in children}

                    if CURRENT_PTR_NAME in by_name and "revisions" in by_name:
                        ptr = read_json_file(str(by_name[CURRENT_PTR_NAME]["id"]))
                        rev_id = str(ptr.get("revision_id", "")).strip()
                        if rev_id and "/" not in rev_id and ".." not in rev_id:
                            rev_dirs = list_files(
                                f"'{by_name['revisions']['id']}' in parents and name = '{_escape_drive_q(rev_id)}' "
                                f"and mimeType = '{FOLDER_MIME}' and trashed = false"
                            )
                            if rev_dirs:
                                mf_items = list_files(
                                    f"'{rev_dirs[0]['id']}' in parents and name = '{MANIFEST_NAME}' and trashed = false"
                                )
                                if mf_items:
                                    manifest = read_json_file(str(mf_items[0]["id"]))
                    elif MANIFEST_NAME in by_name:
                        manifest = read_json_file(str(by_name[MANIFEST_NAME]["id"]))

                    # Align strictly with `remote/drive_sync.py::cmd_check_cache`!
                    files_map = manifest.get("files")
                    if isinstance(files_map, dict) and len(files_map) > 0:
                        file_count = len(files_map)
                        ready = True
                        status = "ready"
                        if expected_models and key in expected_models:
                            exp_repo, exp_rev = expected_models[key]
                            if exp_repo and manifest.get("repo_id") != exp_repo:
                                ready = False
                                status = "mismatch"
                                reason = f"repo_mismatch: cached={manifest.get('repo_id')!r} expected={exp_repo!r}"
                            elif exp_rev and manifest.get("revision") != exp_rev:
                                ready = False
                                status = "mismatch"
                                reason = f"revision_mismatch: cached={manifest.get('revision')!r} expected={exp_rev!r}"
                    else:
                        status = "missing"
                        reason = "manifest_missing_or_empty"
                except (httpx.HTTPError, ValueError) as exc:
                    manifest = {}
                    ready = False
                    status = "error"
                    scan_error = str(exc)
                    partial_error = True
                    file_count = 0

                size_gb = manifest.get("size_gb")
                if size_gb is None and isinstance(manifest.get("total_bytes"), (int, float)):
                    size_gb = round(float(manifest["total_bytes"]) / (1024**3), 2)

                models_info.append(
                    {
                        "key": key,
                        "drive_path": f"MyDrive/{drive_root_name}/models/{key}",
                        "ready": ready,
                        "status": status,
                        "reason": reason,
                        "scan_error": scan_error,
                        "stale": False,
                        "revision_id": manifest.get("revision_id"),
                        "revision": manifest.get("revision"),
                        "file_count": int(file_count),
                        "size_gb": float(size_gb) if isinstance(size_gb, (int, float)) else 0.0,
                        "repo_id": manifest.get("repo_id"),
                        "downloaded_at": manifest.get("downloaded_at"),
                        "staged_on_nvme": False,
                    }
                )

        datasets_info: list[dict[str, Any]] = []
        if "datasets" in subfolders:
            ds_items = sorted(
                list_files(f"'{subfolders['datasets']}' in parents and trashed = false"),
                key=lambda item: str(item.get("name", "")),
            )
            for item in ds_items:
                name = str(item.get("name", ""))
                if not name or name.startswith("."):
                    continue
                is_dir = item.get("mimeType") == FOLDER_MIME
                raw_size = int(item["size"]) if str(item.get("size", "")).isdigit() else 0
                datasets_info.append(
                    {
                        "name": name,
                        "drive_path": f"MyDrive/{drive_root_name}/datasets/{name}",
                        "kind": "directory" if is_dir else "file",
                        "file_count": 1 if not is_dir else None,
                        "size_mb": round(raw_size / (1024**2), 2) if raw_size else None,
                    }
                )

        checkpoints_info: list[dict[str, Any]] = []
        if "checkpoints" in subfolders:
            ckpt_items = sorted(
                list_files(f"'{subfolders['checkpoints']}' in parents and mimeType = '{FOLDER_MIME}' and trashed = false"),
                key=lambda item: str(item.get("name", "")),
            )
            for item in ckpt_items:
                job_id = str(item.get("name", ""))
                if not job_id or job_id.startswith("."):
                    continue
                ckpt_size_mb: float | None = None
                try:
                    ckpt_files = list_files(
                        f"'{item['id']}' in parents and mimeType != '{FOLDER_MIME}' and trashed = false"
                    )
                    total_bytes = sum(int(f["size"]) for f in ckpt_files if str(f.get("size", "")).isdigit())
                    if ckpt_files:
                        ckpt_size_mb = round(total_bytes / (1024**2), 2)
                except (httpx.HTTPError, ValueError):
                    ckpt_size_mb = None
                checkpoints_info.append(
                    {
                        "job_id": job_id,
                        "drive_path": f"MyDrive/{drive_root_name}/checkpoints/{job_id}",
                        "size_mb": ckpt_size_mb,
                        "modified_time": item.get("modifiedTime"),
                    }
                )

        return {
            "ok": True,
            "source": "drive_api",
            "drive_root": f"MyDrive/{drive_root_name}",
            "account_fingerprint": account_fingerprint,
            "drive_exists": True,
            "partial_error": partial_error or truncated,
            "truncated": truncated,
            "scanned_at": datetime.now(UTC).isoformat(),
            "models": models_info,
            "datasets": datasets_info,
            "checkpoints": checkpoints_info,
        }


def _mutate_with_retry(
    client: httpx.Client,
    method: str,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    content: bytes | None = None,
    json_body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    allow_404_on_retry: bool = False,
) -> httpx.Response:
    last_exc: Exception | None = None
    for attempt in range(2):
        try:
            resp = client.request(method, url, params=params, content=content, json=json_body, headers=headers)
            if allow_404_on_retry and attempt > 0 and resp.status_code == 404:
                return resp
            resp.raise_for_status()
            return resp
        except (httpx.TransportError, httpx.HTTPStatusError) as exc:
            last_exc = exc
            if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code < 500:
                raise
            if attempt == 0:
                time.sleep(0.4)
    assert last_exc is not None
    raise last_exc


def _is_loadable_weight_rel_path(rel: str, runtime: str = "") -> bool:
    """Return True only for actual runtime-loadable model weight files (excluding optimizer.pt, training_args.bin, etc.)."""
    base = rel.rsplit("/", 1)[-1]
    low = base.lower()
    rt = runtime.strip().lower()
    if rt == "llama_cpp":
        return low.endswith(".gguf")
    if rt in ("transformers", "vllm"):
        return low.endswith(".safetensors") or bool(_LOADABLE_BIN_WEIGHT_RE.match(base))
    if rt.startswith("diffusers_"):
        return low.endswith((".safetensors", ".gguf")) or bool(_LOADABLE_BIN_WEIGHT_RE.match(base))
    return low.endswith((".safetensors", ".gguf")) or bool(_LOADABLE_BIN_WEIGHT_RE.match(base))


def _is_shard_index_rel_path(rel: str) -> bool:
    return bool(_SHARD_INDEX_RE.search(rel.rsplit("/", 1)[-1]))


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


def prune_drive_model_via_api(
    access_token: str,
    drive_root_name: str,
    model_key: str,
    *,
    allow_patterns: Sequence[str] = (),
    ignore_patterns: Sequence[str] = (),
    expected_repo: str = "",
    runtime: str = "",
    required_paths: Sequence[str] = (),
    required_weight_exts: Sequence[str] = (),
    exclusive_writer: bool = False,
    delete_old_revision: bool | None = None,
    dry_run: bool = False,
    timeout: float = 60.0,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    """Atomically replace a cached Google Drive model revision with a pruned copy and swap `current.json`.

    Never mutates the active revision in place: copies ONLY verified retained files server-side into a new
    `revisions/<new_rev_id>`, validates every retained digest, component weight, and shard index `weight_map`,
    writes `.cws_manifest.json`, updates `current.json` (using `If-Match` when the server provides an ETag,
    or requiring `exclusive_writer=True` when the server lacks conditional-write ETags such as Google Drive v3),
    and optionally deletes the superseded revision folder only after pointer swap succeeds.
    """
    should_delete_old = exclusive_writer if delete_old_revision is None else bool(delete_old_revision)
    headers = {"Authorization": f"Bearer {access_token}"}
    with httpx.Client(headers=headers, timeout=timeout, transport=transport) as client:
        truncated = False

        def list_files(q: str) -> list[dict[str, Any]]:
            nonlocal truncated
            results: list[dict[str, Any]] = []
            page_token: str | None = None
            for page_idx in range(MAX_DRIVE_PAGES):
                params: dict[str, Any] = {
                    "q": q,
                    "fields": "nextPageToken,files(id,name,mimeType,size,modifiedTime,sha256Checksum)",
                    "pageSize": 200,
                    "supportsAllDrives": "false",
                }
                if page_token:
                    params["pageToken"] = page_token
                resp = _request_with_retry(client, DRIVE_API_FILES_URL, params)
                data = resp.json()
                if not isinstance(data, dict):
                    break
                results.extend(f for f in (data.get("files") or []) if isinstance(f, dict))
                next_tok = data.get("nextPageToken")
                if not isinstance(next_tok, str) or not next_tok:
                    break
                if page_idx + 1 >= MAX_DRIVE_PAGES:
                    truncated = True
                    break
                page_token = next_tok
            return results

        def read_json_file(file_id: str) -> dict[str, Any]:
            resp = _request_with_retry(client, f"{DRIVE_API_FILES_URL}/{file_id}", {"alt": "media"})
            parsed = resp.json()
            return parsed if isinstance(parsed, dict) else {}

        def read_file_meta(file_id: str) -> tuple[dict[str, Any], str | None]:
            resp = _request_with_retry(
                client,
                f"{DRIVE_API_FILES_URL}/{file_id}",
                {"fields": "id,name,size,version,headRevisionId,sha256Checksum"},
            )
            parsed = resp.json()
            meta = parsed if isinstance(parsed, dict) else {}
            etag = resp.headers.get("etag") or resp.headers.get("ETag")
            return meta, (etag.strip() if isinstance(etag, str) and etag.strip() else None)

        def verify_file_digest(file_id: str, rel: str, reported_sha: str | None, exp_size: int, exp_sha: str) -> None:
            want = exp_sha.lower()
            if reported_sha is not None:
                if reported_sha.lower() != want:
                    raise RuntimeError(
                        f"模型 '{model_key}' 的保留文件 '{rel}' SHA-256 校验失败（Drive={reported_sha[:12]}, manifest={want[:12]}），已中止"
                    )
                return
            if exp_size > _MAX_DIRECT_HASH_BYTES:
                raise RuntimeError(
                    f"模型 '{model_key}' 的保留文件 '{rel}' 缺少 Drive sha256Checksum 且体积超过直接校验上限，已拒绝发布未核验摘要"
                )
            resp = _request_with_retry(client, f"{DRIVE_API_FILES_URL}/{file_id}", {"alt": "media"})
            actual_bytes = resp.content
            if len(actual_bytes) != exp_size:
                raise RuntimeError(
                    f"模型 '{model_key}' 的保留文件 '{rel}' 实际内容长度不符（actual={len(actual_bytes)}, manifest={exp_size}），已中止"
                )
            actual_sha = hashlib.sha256(actual_bytes).hexdigest()
            if actual_sha != want:
                raise RuntimeError(
                    f"模型 '{model_key}' 的保留文件 '{rel}' 实际内容 SHA-256 校验失败（actual={actual_sha[:12]}, manifest={want[:12]}），已中止"
                )

        def walk_revision(root_folder_id: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
            files_out: list[dict[str, Any]] = []
            folders_out: list[dict[str, Any]] = []

            def _recurse(folder_id: str, prefix: str, depth: int) -> None:
                children = list_files(f"'{folder_id}' in parents and trashed = false")
                for item in children:
                    name = str(item.get("name") or "")
                    item_id = str(item.get("id") or "")
                    if not name or not item_id:
                        continue
                    rel = f"{prefix}/{name}" if prefix else name
                    if item.get("mimeType") == FOLDER_MIME:
                        folders_out.append({"id": item_id, "rel": rel, "depth": depth, "parent_id": folder_id})
                        _recurse(item_id, rel, depth + 1)
                    else:
                        if depth == 0 and name in (MANIFEST_NAME, CURRENT_PTR_NAME):
                            continue
                        raw_size = int(item["size"]) if str(item.get("size", "")).isdigit() else None
                        raw_sha = item.get("sha256Checksum")
                        sha_clean = str(raw_sha).strip().lower() if isinstance(raw_sha, str) and raw_sha.strip() else None
                        files_out.append(
                            {
                                "id": item_id,
                                "rel": rel,
                                "size": raw_size,
                                "sha256": sha_clean,
                                "parent_id": folder_id,
                            }
                        )

            _recurse(root_folder_id, "", 0)
            return files_out, folders_out

        def create_folder_idempotent(name: str, parent_id: str) -> str:
            for attempt in range(2):
                try:
                    resp = client.post(
                        DRIVE_API_FILES_URL,
                        params={"fields": "id,name,mimeType"},
                        json={"name": name, "mimeType": FOLDER_MIME, "parents": [parent_id]},
                    )
                    resp.raise_for_status()
                    fid = str(resp.json().get("id") or "")
                    if not fid:
                        raise RuntimeError(f"创建 Drive 目录 '{name}' 未返回有效 id")
                    return fid
                except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                    if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code < 500:
                        raise
                    if attempt == 0:
                        time.sleep(0.4)
                        existing = list_files(
                            f"'{parent_id}' in parents and name = '{_escape_drive_q(name)}' "
                            f"and mimeType = '{FOLDER_MIME}' and trashed = false"
                        )
                        if len(existing) == 1:
                            return str(existing[0]["id"])
                        if len(existing) > 1:
                            raise RuntimeError(f"创建 Drive 目录 '{name}' 重试时检测到重名目录，已中止") from exc
                    else:
                        raise
            raise RuntimeError(f"创建 Drive 目录 '{name}' 失败")

        def create_file_idempotent(name: str, parent_id: str, mime_type: str) -> str:
            for attempt in range(2):
                try:
                    resp = client.post(
                        DRIVE_API_FILES_URL,
                        params={"fields": "id,name,mimeType"},
                        json={"name": name, "mimeType": mime_type, "parents": [parent_id]},
                    )
                    resp.raise_for_status()
                    fid = str(resp.json().get("id") or "")
                    if not fid:
                        raise RuntimeError(f"创建 Drive 文件 '{name}' 未返回有效 id")
                    return fid
                except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                    if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code < 500:
                        raise
                    if attempt == 0:
                        time.sleep(0.4)
                        existing = list_files(
                            f"'{parent_id}' in parents and name = '{_escape_drive_q(name)}' "
                            f"and mimeType != '{FOLDER_MIME}' and trashed = false"
                        )
                        if len(existing) == 1:
                            return str(existing[0]["id"])
                        if len(existing) > 1:
                            raise RuntimeError(f"创建 Drive 文件 '{name}' 重试时检测到重名副本，已中止") from exc
                    else:
                        raise
            raise RuntimeError(f"创建 Drive 文件 '{name}' 失败")

        def copy_file_idempotent(src_file_id: str, name: str, parent_id: str) -> dict[str, Any]:
            for attempt in range(2):
                try:
                    resp = client.post(
                        f"{DRIVE_API_FILES_URL}/{src_file_id}/copy",
                        params={"fields": "id,name,size,sha256Checksum"},
                        json={"name": name, "parents": [parent_id]},
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    if not isinstance(data, dict) or not data.get("id"):
                        raise RuntimeError(f"服务端复制文件 '{name}' 未返回有效 id")
                    return data
                except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                    if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code < 500:
                        raise
                    if attempt == 0:
                        time.sleep(0.4)
                        existing = list_files(
                            f"'{parent_id}' in parents and name = '{_escape_drive_q(name)}' "
                            f"and mimeType != '{FOLDER_MIME}' and trashed = false"
                        )
                        if len(existing) == 1:
                            return existing[0]
                        if len(existing) > 1:
                            raise RuntimeError(f"复制文件 '{name}' 重试时检测到重名副本，已中止") from exc
                    else:
                        raise
            raise RuntimeError(f"服务端复制文件 '{name}' 失败")

        # 1. Strictly unique path resolution (never guess on duplicate Drive names!)
        safe_root = _escape_drive_q(drive_root_name)
        roots = list_files(
            f"name = '{safe_root}' and 'root' in parents and mimeType = '{FOLDER_MIME}' and trashed = false"
        )
        if len(roots) != 1:
            raise RuntimeError(f"Google Drive 根目录 '{drive_root_name}' 匹配数异常（{len(roots)}），已中止精简")
        models_dirs = list_files(
            f"'{roots[0]['id']}' in parents and name = 'models' and mimeType = '{FOLDER_MIME}' and trashed = false"
        )
        if len(models_dirs) != 1:
            raise RuntimeError(f"Google Drive 目录 '{drive_root_name}/models' 匹配数异常（{len(models_dirs)}），已中止精简")
        model_dirs = list_files(
            f"'{models_dirs[0]['id']}' in parents and name = '{_escape_drive_q(model_key)}' "
            f"and mimeType = '{FOLDER_MIME}' and trashed = false"
        )
        if len(model_dirs) != 1:
            raise RuntimeError(f"Google Drive 模型目录 '{model_key}' 匹配数异常（{len(model_dirs)}），已中止精简")

        model_dir_id = str(model_dirs[0]["id"])
        top_children = list_files(f"'{model_dir_id}' in parents and trashed = false")
        if truncated:
            raise RuntimeError(f"列举模型 '{model_key}' 顶层目录发生分页截断，已拒绝精简")
        ptr_matches = [c for c in top_children if str(c.get("name") or "") == CURRENT_PTR_NAME]
        revs_matches = [c for c in top_children if str(c.get("name") or "") == "revisions"]
        if len(ptr_matches) != 1 or ptr_matches[0].get("mimeType") == FOLDER_MIME:
            raise RuntimeError(f"模型 '{model_key}' 的 {CURRENT_PTR_NAME} 数量或类型异常（{len(ptr_matches)}），已拒绝精简")
        if len(revs_matches) != 1 or revs_matches[0].get("mimeType") != FOLDER_MIME:
            raise RuntimeError(f"模型 '{model_key}' 的 revisions 目录数量或类型异常（{len(revs_matches)}），已拒绝精简")

        ptr_file_id = str(ptr_matches[0]["id"])
        revisions_folder_id = str(revs_matches[0]["id"])
        ptr_meta, ptr_etag = read_file_meta(ptr_file_id)
        ptr = read_json_file(ptr_file_id)
        active_rev_id = str(ptr.get("revision_id", "")).strip()
        if not active_rev_id or "/" in active_rev_id or ".." in active_rev_id:
            raise RuntimeError(f"模型 '{model_key}' 的 {CURRENT_PTR_NAME} revision_id 非法：{active_rev_id!r}")

        rev_entries = list_files(
            f"'{revisions_folder_id}' in parents and mimeType = '{FOLDER_MIME}' and trashed = false"
        )
        active_rev_dirs = [r for r in rev_entries if str(r.get("name")) == active_rev_id]
        if len(active_rev_dirs) != 1:
            raise RuntimeError(
                f"模型 '{model_key}' 的活跃版本目录 '{active_rev_id}' 匹配数异常（{len(active_rev_dirs)}），已中止精简"
            )
        active_rev_folder_id = str(active_rev_dirs[0]["id"])

        mf_items = list_files(
            f"'{active_rev_folder_id}' in parents and name = '{MANIFEST_NAME}' and trashed = false"
        )
        if len(mf_items) != 1 or mf_items[0].get("mimeType") == FOLDER_MIME:
            raise RuntimeError(f"模型 '{model_key}' 的清单文件 {MANIFEST_NAME} 数量或类型异常（{len(mf_items)}），已中止精简")
        manifest_file_id = str(mf_items[0]["id"])
        manifest = read_json_file(manifest_file_id)
        if expected_repo and manifest.get("repo_id") != expected_repo:
            raise RuntimeError(
                f"模型 '{model_key}' 的缓存 repo_id ({manifest.get('repo_id')!r}) 与预期 ({expected_repo!r}) 不符，已中止精简"
            )
        manifest_files = manifest.get("files")
        if not isinstance(manifest_files, dict) or not manifest_files:
            raise RuntimeError(f"模型 '{model_key}' 的 {MANIFEST_NAME} 缺少有效 files 清单，已中止精简")

        # 2. Walk live active revision and enforce strict completeness, uniqueness, and digest integrity
        live_files, live_folders = walk_revision(active_rev_folder_id)
        if truncated:
            raise RuntimeError(f"列举模型 '{model_key}' 的 Drive 目录发生分页截断，已拒绝精简以防误删")

        live_by_rel: dict[str, list[dict[str, Any]]] = {}
        for item in live_files:
            live_by_rel.setdefault(item["rel"], []).append(item)

        folders_by_rel: dict[str, list[dict[str, Any]]] = {}
        for folder in live_folders:
            folders_by_rel.setdefault(folder["rel"], []).append(folder)

        keep_rels = set(
            filter_repo_paths(
                manifest_files.keys(),
                allow_patterns=allow_patterns,
                ignore_patterns=ignore_patterns,
            )
        )
        live_keep_rels = set(
            filter_repo_paths(
                live_by_rel.keys(),
                allow_patterns=allow_patterns,
                ignore_patterns=ignore_patterns,
            )
        )
        if not keep_rels:
            raise RuntimeError(f"模型 '{model_key}' 应用过滤规则后保留文件为空，已拒绝精简")

        untracked_wanted = sorted(live_keep_rels - keep_rels)
        if untracked_wanted:
            raise RuntimeError(
                f"模型 '{model_key}' 在 Drive 上存在未被 {MANIFEST_NAME} 记录的应保留文件 {untracked_wanted[:5]}，已拒绝精简以防误删"
            )
        missing_live = sorted(keep_rels - live_keep_rels)
        if missing_live:
            raise RuntimeError(f"模型 '{model_key}' 在 Drive 上缺少应保留文件 {missing_live[:5]}，已拒绝精简")

        missing_required = [req for req in required_paths if req not in keep_rels]
        if missing_required:
            raise RuntimeError(f"模型 '{model_key}' 精简结果缺少必需文件 {missing_required}，已拒绝精简")

        keep_ancestor_dirs: set[str] = set()
        for rel in keep_rels:
            parts = rel.split("/")
            for idx in range(1, len(parts)):
                keep_ancestor_dirs.add("/".join(parts[:idx]))

        dup_kept_dirs = sorted(d for d in keep_ancestor_dirs if len(folders_by_rel.get(d, [])) != 1)
        if dup_kept_dirs:
            raise RuntimeError(f"模型 '{model_key}' 的保留目录在 Drive 中数量异常（存在重名或缺失）{dup_kept_dirs[:5]}，已中止精简")

        dup_kept_files = sorted(rel for rel in keep_rels if len(live_by_rel[rel]) != 1)
        if dup_kept_files:
            raise RuntimeError(f"模型 '{model_key}' 的保留文件在 Drive 中存在重名副本 {dup_kept_files[:5]}，已中止精简")

        for rel in sorted(keep_rels):
            entry = manifest_files.get(rel)
            if not isinstance(entry, dict):
                raise TypeError(f"模型 '{model_key}' 的清单条目 '{rel}' 格式无效，已中止精简")
            exp_size = entry.get("size")
            if isinstance(exp_size, bool) or not isinstance(exp_size, int) or exp_size < 0:
                raise RuntimeError(f"模型 '{model_key}' 的清单条目 '{rel}' 缺少有效整数 size，已中止精简")
            exp_sha = entry.get("sha256")
            if not isinstance(exp_sha, str) or not _SHA256_HEX_RE.fullmatch(exp_sha):
                raise RuntimeError(f"模型 '{model_key}' 的清单条目 '{rel}' 缺少有效 64 位 SHA-256，已中止精简")

            live_item = live_by_rel[rel][0]
            live_size = live_item.get("size")
            if live_size is not None and live_size != exp_size:
                raise RuntimeError(
                    f"模型 '{model_key}' 的保留文件 '{rel}' 大小不匹配（Drive={live_size}, manifest={exp_size}），已拒绝精简"
                )
            verify_file_digest(live_item["id"], rel, live_item.get("sha256"), exp_size, exp_sha)

        # 3. Runtime weight, Diffusers component, and exact shard-index integrity guards
        rt_lower = runtime.strip().lower()
        # Preserve an existing pipeline `model_index.json` unconditionally (even for direct API callers)
        if "model_index.json" in live_by_rel and "model_index.json" not in keep_rels:
            raise RuntimeError(f"模型 '{model_key}' 的管线索引文件 'model_index.json' 被过滤排除，已拒绝精简")
        if rt_lower.startswith("diffusers_") and "model_index.json" not in keep_rels:
            raise RuntimeError(f"Diffusers 模型 '{model_key}' 缺少必需文件 'model_index.json'，已拒绝精简")

        ext_filter = tuple(ext.lower() for ext in required_weight_exts) if required_weight_exts else ()
        kept_loadable_weights = [
            rel
            for rel in keep_rels
            if _is_loadable_weight_rel_path(rel, rt_lower) and (not ext_filter or rel.lower().endswith(ext_filter))
        ]
        if not kept_loadable_weights:
            raise RuntimeError(
                f"模型 '{model_key}' 精简后不包含任何可加载模型权重文件（不含 optimizer/training_args 等训练状态），已拒绝精简"
            )

        is_gguf_only_runtime = rt_lower == "llama_cpp" or ext_filter == (".gguf",) or all(
            rel.lower().endswith(".gguf") for rel in kept_loadable_weights
        ) and rt_lower not in ("transformers", "vllm")
        if "model_index.json" not in live_by_rel and not is_gguf_only_runtime:
            # Flat Transformers / vLLM repos: preserve existing root config & tokenizer files
            for root_req in ("config.json", "tokenizer_config.json", "tokenizer.json", "tokenizer.model", "vocab.json", "merges.txt"):
                if root_req in live_by_rel and root_req not in keep_rels:
                    raise RuntimeError(f"模型 '{model_key}' 的必需根目录文件 '{root_req}' 被过滤排除，已拒绝精简")

        if "model_index.json" in keep_rels:
            model_index = read_json_file(live_by_rel["model_index.json"][0]["id"])
            if not isinstance(model_index, dict) or not model_index:
                raise RuntimeError(f"模型 '{model_key}' 的 model_index.json 无法解析，已拒绝精简")
            for comp_name, comp_val in model_index.items():
                if not _is_diffusers_component_decl(comp_name, comp_val):
                    continue
                prefix = f"{comp_name}/"
                live_comp_files = [r for r in live_by_rel if r.startswith(prefix)]
                if live_comp_files:
                    kept_comp_files = [r for r in keep_rels if r.startswith(prefix)]
                    if not kept_comp_files:
                        raise RuntimeError(f"模型 '{model_key}' 的组件 '{comp_name}' 过滤后被完全清空，已拒绝精简")
                for req_name in _COMPONENT_ESSENTIAL_FILES:
                    req_rel = f"{prefix}{req_name}"
                    if req_rel in live_by_rel and req_rel not in keep_rels:
                        raise RuntimeError(f"模型 '{model_key}' 的组件必需文件 '{req_rel}' 被过滤排除，已拒绝精简")
                live_comp_weights = [r for r in live_comp_files if _is_loadable_weight_rel_path(r, rt_lower)]
                if live_comp_weights:
                    kept_comp_weights = [r for r in keep_rels if r.startswith(prefix) and _is_loadable_weight_rel_path(r, rt_lower)]
                    if not kept_comp_weights:
                        raise RuntimeError(
                            f"模型 '{model_key}' 的组件 '{comp_name}' 过滤后无任何可加载权重文件，已拒绝精简"
                        )

        # Bidirectional shard-index verification using each live index's actual `weight_map`:
        # (a) Every retained index must retain ALL shards referenced in its `weight_map`.
        # (b) No dropped index may still have any of its `weight_map` shards retained in `keep_rels`.
        # (c) Every retained numbered shard set must be complete (1..N) and (for safetensors/bin) covered by a retained index.
        retained_indexed_by_dir: dict[str, set[str]] = {}
        for idx_rel in sorted(live_by_rel):
            if not _is_shard_index_rel_path(idx_rel):
                continue
            parent_dir = idx_rel.rsplit("/", 1)[0] if "/" in idx_rel else ""
            if idx_rel not in keep_rels and parent_dir not in keep_ancestor_dirs and parent_dir != "":
                continue
            idx_data = read_json_file(live_by_rel[idx_rel][0]["id"])
            weight_map = idx_data.get("weight_map")
            if idx_rel in keep_rels:
                if not isinstance(weight_map, dict) or not weight_map:
                    raise RuntimeError(f"模型 '{model_key}' 的分片索引 '{idx_rel}' 缺少有效 weight_map，已拒绝精简")
                referenced_shards = sorted({str(v) for v in weight_map.values() if isinstance(v, str) and v})
                missing_shards = [
                    (f"{parent_dir}/{shard}" if parent_dir else shard)
                    for shard in referenced_shards
                    if (f"{parent_dir}/{shard}" if parent_dir else shard) not in keep_rels
                ]
                if missing_shards:
                    raise RuntimeError(
                        f"模型 '{model_key}' 的分片索引 '{idx_rel}' 引用的分片文件被过滤排除 {missing_shards[:5]}，已拒绝精简"
                    )
                retained_indexed_by_dir.setdefault(parent_dir, set()).update(
                    f"{parent_dir}/{shard}" if parent_dir else shard for shard in referenced_shards
                )
            elif isinstance(weight_map, dict) and weight_map:
                referenced_rels = {
                    (f"{parent_dir}/{v}" if parent_dir else str(v))
                    for v in weight_map.values()
                    if isinstance(v, str) and v
                }
                orphaned_shards = sorted(referenced_rels & keep_rels)
                if orphaned_shards:
                    raise RuntimeError(
                        f"模型 '{model_key}' 保留了分片权重 {orphaned_shards[:3]}，但对应的分片索引文件 '{idx_rel}' 被过滤排除，已拒绝精简"
                    )

        shard_groups: dict[tuple[str, str, int, str, str], dict[int, str]] = {}
        for rel in sorted(keep_rels):
            parent_dir = rel.rsplit("/", 1)[0] if "/" in rel else ""
            base = rel.rsplit("/", 1)[-1]
            m = _NUMBERED_SHARD_RE.match(base)
            if not m:
                continue
            key = (parent_dir, m.group("prefix"), int(m.group("total")), m.group("suffix"), m.group("ext").lower())
            shard_groups.setdefault(key, {})[int(m.group("idx"))] = rel
        for (parent_dir, prefix, total_num, suffix, ext), present in shard_groups.items():
            if total_num < 1 or set(present.keys()) != set(range(1, total_num + 1)):
                missing_nums = sorted(set(range(1, max(1, total_num) + 1)) - set(present.keys()))
                raise RuntimeError(
                    f"模型 '{model_key}' 精简后的分片权重 '{prefix}*-of-{total_num:05d}{suffix}.{ext}' 缺少分片编号 {missing_nums[:5]}，已拒绝精简"
                )
            if ext in ("safetensors", "bin"):
                covered = retained_indexed_by_dir.get(parent_dir, set())
                uncovered = sorted(set(present.values()) - covered)
                if uncovered:
                    raise RuntimeError(
                        f"模型 '{model_key}' 精简后的分片权重 {uncovered[:3]} 缺少对应的 .index.json 分片索引文件，已拒绝精简"
                    )

        unwanted_folder_rels = sorted({f["rel"] for f in live_folders if f["rel"] not in keep_ancestor_dirs})
        unwanted_files = [f for f in live_files if f["rel"] not in keep_rels]
        sibling_revisions = sorted(
            str(r.get("name") or "") for r in rev_entries if str(r.get("name") or "") and str(r.get("name")) != active_rev_id
        )

        before_bytes = sum(int(m.get("size", 0)) for m in manifest_files.values() if isinstance(m, dict))
        after_bytes = sum(int(manifest_files[rel]["size"]) for rel in keep_rels)
        reclaimed_live_bytes = sum(int(f["size"] or 0) for f in unwanted_files)
        revision_needs_replace = bool(unwanted_files or unwanted_folder_rels or set(manifest_files.keys()) != keep_rels)

        summary: dict[str, Any] = {
            "ok": True,
            "dry_run": dry_run,
            "changed": revision_needs_replace,
            "model_key": model_key,
            "old_revision_id": active_rev_id,
            "new_revision_id": active_rev_id,
            "before_file_count": len(manifest_files),
            "after_file_count": len(keep_rels),
            "before_size_gb": round(before_bytes / (1024**3), 2),
            "after_size_gb": round(after_bytes / (1024**3), 2),
            "reclaimed_gb": round(max(0, before_bytes - after_bytes) / (1024**3), 2),
            "reclaimed_live_gb": round(reclaimed_live_bytes / (1024**3), 2),
            "dropped_folders": unwanted_folder_rels,
            "dropped_files": sorted(f["rel"] for f in unwanted_files),
            "sibling_revisions": sibling_revisions,
            "old_revision_deleted": False,
        }
        if dry_run or not revision_needs_replace:
            return summary

        # Enforce writer coordination before mutating `current.json`:
        # require EITHER server-enforced HTTP ETag/If-Match OR caller-asserted exclusive writer lock!
        if not exclusive_writer and not ptr_etag:
            raise RuntimeError(
                f"服务端未提供 {CURRENT_PTR_NAME} ETag，无法进行无锁条件写入；"
                "请通过持有模型锁并确认无活跃 Colab 实例的 WorkstationManager.prune_drive_model 调用"
            )

        new_rev_id = f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
        new_rev_folder_id = create_folder_idempotent(new_rev_id, revisions_folder_id)
        ptr_patch_attempted = False
        try:
            new_folder_ids: dict[str, str] = {"": new_rev_folder_id}
            for rel_dir in sorted(keep_ancestor_dirs, key=lambda s: (s.count("/"), s)):
                parent_rel = "/".join(rel_dir.split("/")[:-1])
                base_name = rel_dir.rsplit("/", 1)[-1]
                new_folder_ids[rel_dir] = create_folder_idempotent(base_name, new_folder_ids[parent_rel])

            for rel in sorted(keep_rels):
                parent_rel = "/".join(rel.split("/")[:-1])
                base_name = rel.rsplit("/", 1)[-1]
                src_item = live_by_rel[rel][0]
                copied = copy_file_idempotent(src_item["id"], base_name, new_folder_ids[parent_rel])
                exp_size = int(manifest_files[rel]["size"])
                exp_sha = str(manifest_files[rel]["sha256"]).lower()
                copied_size = int(copied["size"]) if str(copied.get("size", "")).isdigit() else None
                if copied_size is not None and copied_size != exp_size:
                    raise RuntimeError(f"新版本复制校验失败：'{rel}' 大小不符（{copied_size} != {exp_size}）")
                copied_sha_raw = copied.get("sha256Checksum")
                copied_sha = (
                    str(copied_sha_raw).strip().lower()
                    if isinstance(copied_sha_raw, str) and copied_sha_raw.strip()
                    else None
                )
                verify_file_digest(str(copied["id"]), rel, copied_sha, exp_size, exp_sha)

            # Verify the newly constructed revision tree BEFORE writing manifest or swapping pointer!
            post_files, _post_folders = walk_revision(new_rev_folder_id)
            if truncated:
                raise RuntimeError(f"校验新精简版本 '{new_rev_id}' 发生分页截断，已回滚")
            post_rels = [f["rel"] for f in post_files]
            if len(post_rels) != len(set(post_rels)) or set(post_rels) != keep_rels:
                missing_post = sorted(keep_rels - set(post_rels))
                extra_post = sorted(set(post_rels) - keep_rels)
                raise RuntimeError(f"新精简版本校验失败（missing={missing_post[:5]}, extra={extra_post[:5]}），已回滚")
            for item in post_files:
                exp_entry = manifest_files[item["rel"]]
                exp_size = int(exp_entry["size"])
                exp_sha = str(exp_entry["sha256"]).lower()
                if item["size"] is not None and item["size"] != exp_size:
                    raise RuntimeError(f"新精简版本文件大小校验失败：{item['rel']}")
                verify_file_digest(item["id"], item["rel"], item.get("sha256"), exp_size, exp_sha)

            new_files_map = {
                rel: {
                    "size": int(manifest_files[rel]["size"]),
                    "sha256": str(manifest_files[rel]["sha256"]).lower(),
                }
                for rel in sorted(keep_rels)
            }
            updated_manifest = dict(manifest)
            updated_manifest["revision_id"] = new_rev_id
            updated_manifest["pruned_from_revision_id"] = active_rev_id
            updated_manifest["files"] = new_files_map
            updated_manifest["file_count"] = len(new_files_map)
            updated_manifest["total_bytes"] = after_bytes
            updated_manifest["size_gb"] = round(after_bytes / (1024**3), 2)
            updated_manifest["allow_patterns"] = list(allow_patterns)
            updated_manifest["ignore_patterns"] = list(ignore_patterns)
            updated_manifest["pruned_at"] = datetime.now(UTC).isoformat()

            new_mf_id = create_file_idempotent(MANIFEST_NAME, new_rev_folder_id, "application/json")
            _mutate_with_retry(
                client,
                "PATCH",
                f"{DRIVE_API_UPLOAD_URL}/{new_mf_id}",
                params={"uploadType": "media"},
                content=json.dumps(updated_manifest, ensure_ascii=False, indent=2).encode("utf-8"),
                headers={"Content-Type": "application/json; charset=utf-8"},
            )

            # Pre-swap CAS check on `current.json` content & metadata
            latest_meta, latest_etag = read_file_meta(ptr_file_id)
            latest_ptr = read_json_file(ptr_file_id)
            if str(latest_ptr.get("revision_id", "")).strip() != active_rev_id:
                raise RuntimeError(
                    f"精简期间检测到 {CURRENT_PTR_NAME} 已切换为 '{latest_ptr.get('revision_id')}'，已中止替换以保护并发下载"
                )
            if ptr_meta.get("headRevisionId") and latest_meta.get("headRevisionId") != ptr_meta.get("headRevisionId"):
                raise RuntimeError(f"精简期间检测到 {CURRENT_PTR_NAME} 版本已变更，已中止替换以保护并发下载")
            if ptr_meta.get("version") and latest_meta.get("version") != ptr_meta.get("version"):
                raise RuntimeError(f"精简期间检测到 {CURRENT_PTR_NAME} 版本号已变更，已中止替换以保护并发下载")

            new_ptr_payload = {
                "revision_id": new_rev_id,
                "repo_id": manifest.get("repo_id") or ptr.get("repo_id"),
                "revision": manifest.get("revision") or ptr.get("revision") or "main",
                "published_at": datetime.now(UTC).isoformat(),
            }
            patch_headers = {"Content-Type": "application/json; charset=utf-8"}
            effective_etag = latest_etag or ptr_etag
            if effective_etag:
                patch_headers["If-Match"] = effective_etag

            # Once `PATCH current.json` is attempted, NEVER delete `new_rev_folder_id` in rollback!
            # Even if the request times out or confirmation read fails, `current.json` may already point to `new_rev_id`.
            ptr_patch_attempted = True
            _mutate_with_retry(
                client,
                "PATCH",
                f"{DRIVE_API_UPLOAD_URL}/{ptr_file_id}",
                params={"uploadType": "media"},
                content=json.dumps(new_ptr_payload, ensure_ascii=False, indent=2).encode("utf-8"),
                headers=patch_headers,
            )
            confirmed_ptr = read_json_file(ptr_file_id)
            if str(confirmed_ptr.get("revision_id", "")).strip() != new_rev_id:
                raise RuntimeError(f"{CURRENT_PTR_NAME} 原子切换回读核验失败（当前指向 {confirmed_ptr.get('revision_id')!r}）")
            summary["new_revision_id"] = new_rev_id
        except BaseException:
            if not ptr_patch_attempted:
                with contextlib.suppress(Exception):
                    _mutate_with_retry(
                        client,
                        "DELETE",
                        f"{DRIVE_API_FILES_URL}/{new_rev_folder_id}",
                        allow_404_on_retry=True,
                    )
            raise

        # ONLY delete superseded `old_rev` after confirmed pointer swap AND when caller opted in!
        if should_delete_old:
            try:
                _mutate_with_retry(
                    client,
                    "DELETE",
                    f"{DRIVE_API_FILES_URL}/{active_rev_folder_id}",
                    allow_404_on_retry=True,
                )
                summary["old_revision_deleted"] = True
            except (httpx.HTTPError, RuntimeError) as exc:
                summary["old_revision_deleted"] = False
                summary["old_revision_delete_error"] = str(exc)

        return summary
