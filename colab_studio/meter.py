"""Dual-track CCU billing meter and standardized release report generator."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from colab_studio.config import GPU_CATALOG, gpu_rate, normalize_gpu
from colab_studio.locking import atomic_write_text, file_lock


@dataclass
class MeterEntry:
    session: str
    gpu: str
    rate_ccu_per_hour: float
    started_at: float
    started_iso: str
    endpoint: str = ""
    start_balance_ccu: float | None = None
    note: str = ""


class BillingMeter:
    """Multi-session-safe CCU tracker persisted under `.state/meter.json` with file locking."""

    def __init__(self, state_dir: Path) -> None:
        self.file_path = state_dir / "meter.json"
        self._lock_path = state_dir / ".meter.json.lock"

    def _load_unlocked(self) -> dict[str, dict[str, Any]]:
        if not self.file_path.exists():
            return {}
        try:
            data = json.loads(self.file_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def _save_unlocked(self, data: dict[str, dict[str, Any]]) -> None:
        atomic_write_text(self.file_path, json.dumps(data, ensure_ascii=False, indent=2))

    def get_entry(self, session: str) -> dict[str, Any] | None:
        with file_lock(self._lock_path):
            raw = self._load_unlocked().get(session)
            return dict(raw) if isinstance(raw, dict) else None

    def record_start(
        self,
        session: str,
        gpu: str,
        *,
        endpoint: str = "",
        start_balance_ccu: float | None = None,
        note: str = "",
        now_ts: float | None = None,
    ) -> MeterEntry:
        norm_gpu = normalize_gpu(gpu)
        ts = now_ts if now_ts is not None else time.time()
        with file_lock(self._lock_path):
            data = self._load_unlocked()
            existing = data.get(session)
            if (
                isinstance(existing, dict)
                and existing.get("gpu") == norm_gpu
                and isinstance(existing.get("started_at"), (int, float))
                and (not endpoint or not existing.get("endpoint") or existing.get("endpoint") == endpoint)
            ):
                if endpoint and not existing.get("endpoint"):
                    existing["endpoint"] = endpoint
                    data[session] = existing
                    self._save_unlocked(data)
                return MeterEntry(
                    session=session,
                    gpu=norm_gpu,
                    rate_ccu_per_hour=float(existing.get("rate_ccu_per_hour", gpu_rate(norm_gpu))),
                    started_at=float(existing["started_at"]),
                    started_iso=str(existing.get("started_iso", "")),
                    endpoint=str(existing.get("endpoint", endpoint)),
                    start_balance_ccu=existing.get("start_balance_ccu"),
                    note=str(existing.get("note", note)),
                )

            entry = MeterEntry(
                session=session,
                gpu=norm_gpu,
                rate_ccu_per_hour=gpu_rate(norm_gpu),
                started_at=ts,
                started_iso=datetime.fromtimestamp(ts, tz=UTC).isoformat(),
                endpoint=endpoint,
                start_balance_ccu=start_balance_ccu,
                note=note,
            )
            data[session] = asdict(entry)
            self._save_unlocked(data)
            return entry

    def active_sessions(self, now_ts: float | None = None) -> list[dict[str, Any]]:
        ts = now_ts if now_ts is not None else time.time()
        with file_lock(self._lock_path):
            data = self._load_unlocked()
        items: list[dict[str, Any]] = []
        for session, raw in data.items():
            started_at = float(raw.get("started_at", ts))
            elapsed_sec = max(0.0, ts - started_at)
            rate = float(raw.get("rate_ccu_per_hour", 0.0))
            estimated_ccu = round((elapsed_sec / 3600.0) * rate, 4)
            items.append(
                {
                    "session": session,
                    "endpoint": raw.get("endpoint", ""),
                    "gpu": raw.get("gpu", "UNKNOWN"),
                    "rate_ccu_per_hour": rate,
                    "started_iso": raw.get("started_iso"),
                    "elapsed_sec": round(elapsed_sec, 1),
                    "estimated_ccu": estimated_ccu,
                    "note": raw.get("note", ""),
                }
            )
        return items

    def settle_stop(
        self,
        session: str,
        *,
        target_endpoint: str = "",
        target_endpoint_verified_gone: bool = True,
        fallback_gpu: str | None = None,
        end_balance_ccu: float | None = None,
        current_rate_ccu_per_hour: float | None = None,
        usage_query_status: str = "ok",
        remaining_sessions: list[dict[str, Any]] | None = None,
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        ts = now_ts if now_ts is not None else time.time()
        with file_lock(self._lock_path):
            data = self._load_unlocked()
            existing = data.get(session)
            raw: dict[str, Any] | None = None
            if isinstance(existing, dict):
                recorded_ep = str(existing.get("endpoint", ""))
                # Only pop meter entry if endpoint matches (never delete a newer concurrent session's meter entry!)
                if not target_endpoint or not recorded_ep or recorded_ep == target_endpoint:
                    raw = data.pop(session, None)
                    self._save_unlocked(data)

        gpu = (raw.get("gpu") if isinstance(raw, dict) else None) or (fallback_gpu or "UNKNOWN").upper()
        endpoint = target_endpoint or (str(raw.get("endpoint", "")) if isinstance(raw, dict) else "")
        rate = float(raw.get("rate_ccu_per_hour", gpu_rate(gpu))) if isinstance(raw, dict) else gpu_rate(gpu)
        elapsed_sec: float | None = None
        estimated_ccu: float | None = None
        balance_delta_ccu: float | None = None

        if isinstance(raw, dict) and isinstance(raw.get("started_at"), (int, float)):
            elapsed_sec = max(0.0, ts - float(raw["started_at"]))
            estimated_ccu = round((elapsed_sec / 3600.0) * rate, 3)
            start_bal = raw.get("start_balance_ccu")
            if isinstance(start_bal, (int, float)) and end_balance_ccu is not None:
                balance_delta_ccu = round(max(0.0, float(start_bal) - float(end_balance_ccu)), 3)

        remaining = remaining_sessions or []
        spec = GPU_CATALOG.get(gpu)
        gpu_label = f"{gpu} ({spec.arch}, {rate:.2f} CCU/h)" if spec else f"{gpu} ({rate:.2f} CCU/h)"

        if elapsed_sec is not None:
            mins, secs = divmod(int(elapsed_sec), 60)
            hours, mins = divmod(mins, 60)
            duration_str = f"{hours} 小时 {mins} 分 {secs} 秒" if hours else f"{mins} 分 {secs} 秒"
        else:
            duration_str = "未记录开机打点（非本次启动）"

        active_count = len(remaining)
        if current_rate_ccu_per_hour is not None:
            if current_rate_ccu_per_hour == 0.0 and active_count == 0:
                rate_str = "0.00 CCU/h (已核验停止计费)"
            else:
                rate_str = f"{current_rate_ccu_per_hour:.2f} CCU/h"
        elif usage_query_status == "query_failed":
            rate_str = "未知（colab usage 查询失败，请手动执行 `colab usage` 核验）"
        else:
            rate_str = "未知（未能从 colab usage 解析费率，请手动执行 `colab usage` 核验）"

        endpoint_str = (
            f"{endpoint} (已从活跃列表消失)"
            if endpoint and target_endpoint_verified_gone
            else (f"{endpoint} (未核验释放)" if endpoint else "无记录 endpoint")
        )

        bal_str = f"{end_balance_ccu:.2f} CCU" if end_balance_ccu is not None else "未知"
        cost_str = f"{estimated_ccu:.3f} CCU (按时长折算)" if estimated_ccu is not None else "未知"

        lines = [
            "算力释放与计费核验报告：",
            f"• 已释放会话: {session}",
            f"• 目标实例 Endpoint: {endpoint_str}",
            f"• 剩余活跃实例: {active_count}",
            f"• 账户实时消耗速率: {rate_str}",
            f"• 本次运行机型: {gpu_label}",
            f"• 本次运行时长: {duration_str}",
            f"• 本次估算消耗: {cost_str}",
            f"• 当前账户余额: {bal_str}",
        ]
        if remaining:
            rem_desc = ", ".join(f"{r.get('name')}({r.get('hardware')})" for r in remaining)
            lines.append(f"• 其他仍在运行的会话（未受影响）: {rem_desc}")

        return {
            "session": session,
            "endpoint": endpoint,
            "target_endpoint_verified_gone": target_endpoint_verified_gone,
            "gpu": gpu,
            "rate_ccu_per_hour": rate,
            "elapsed_sec": round(elapsed_sec, 1) if elapsed_sec is not None else None,
            "duration_human": duration_str,
            "estimated_ccu": estimated_ccu,
            "balance_delta_ccu": balance_delta_ccu,
            "end_balance_ccu": end_balance_ccu,
            "current_rate_ccu_per_hour": current_rate_ccu_per_hour,
            "usage_query_status": usage_query_status,
            "remaining_active_sessions": remaining,
            "report_text": "\n".join(lines),
        }
