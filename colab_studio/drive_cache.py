"""Fast, zero-VM Google Drive cache scanner and persistent local snapshot store."""

from __future__ import annotations

import json
import os
import stat
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from colab_studio.locking import atomic_write_text, file_lock

DRIVE_API_FILES_URL = "https://www.googleapis.com/drive/v3/files"
FOLDER_MIME = "application/vnd.google-apps.folder"
MANIFEST_NAME = ".cws_manifest.json"
CURRENT_PTR_NAME = "current.json"
MAX_DRIVE_PAGES = 50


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
