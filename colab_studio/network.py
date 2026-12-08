"""Colab GCP region decoding (from endpoint IDs / CLI logs) and Google proxy exit detection."""

from __future__ import annotations

import bisect
import hashlib
import ipaddress
import json
import os
import re
import stat
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import httpx

from colab_studio.config import ensure_loopback_no_proxy

COLAB_ROUTE_URL = "https://colab.research.google.com"

# Colab endpoint prefixes encode the GCP region + zone cluster, e.g.:
#   gpu-t4-s-usw4a3-... -> usw4 -> us-west4 (zone a)
#   m-s-ase1a0-...      -> ase1 -> asia-east1 (zone a)
#   gpu-t4-s-ass1c0-... -> ass1 -> asia-southeast1 (zone c)
#   m-s-usc1c9-...      -> usc1 -> us-central1 (zone c)
GCP_SHORT_REGION_MAP: dict[str, tuple[str, str]] = {
    "usc1": ("us-central1", "美国·爱荷华"),
    "use1": ("us-east1", "美国·南卡罗来纳"),
    "use4": ("us-east4", "美国·北弗吉尼亚"),
    "use5": ("us-east5", "美国·俄亥俄"),
    "uss1": ("us-south1", "美国·达拉斯"),
    "usw1": ("us-west1", "美国·俄勒冈"),
    "usw2": ("us-west2", "美国·洛杉矶"),
    "usw3": ("us-west3", "美国·盐湖城"),
    "usw4": ("us-west4", "美国·内华达"),
    "na1": ("northamerica-northeast1", "加拿大·蒙特利尔"),
    "nane1": ("northamerica-northeast1", "加拿大·蒙特利尔"),
    "nane2": ("northamerica-northeast2", "加拿大·多伦多"),
    "sae1": ("southamerica-east1", "巴西·圣保罗"),
    "saw1": ("southamerica-west1", "智利·圣地亚哥"),
    "ase1": ("asia-east1", "台湾·彰化"),
    "ase2": ("asia-east2", "中国香港"),
    "asne1": ("asia-northeast1", "日本·东京"),
    "asne2": ("asia-northeast2", "日本·大阪"),
    "asne3": ("asia-northeast3", "韩国·首尔"),
    "ass1": ("asia-southeast1", "新加坡"),
    "ass2": ("asia-southeast2", "印尼·雅加达"),
    "asso1": ("asia-south1", "印度·孟买"),
    "asso2": ("asia-south2", "印度·德里"),
    "ause1": ("australia-southeast1", "澳大利亚·悉尼"),
    "ause2": ("australia-southeast2", "澳大利亚·墨尔本"),
    "euw1": ("europe-west1", "比利时"),
    "euw2": ("europe-west2", "英国·伦敦"),
    "euw3": ("europe-west3", "德国·法兰克福"),
    "euw4": ("europe-west4", "荷兰"),
    "euw6": ("europe-west6", "瑞士·苏黎世"),
    "euw8": ("europe-west8", "意大利·米兰"),
    "euw9": ("europe-west9", "法国·巴黎"),
    "eun1": ("europe-north1", "芬兰"),
    "euc2": ("europe-central2", "波兰·华沙"),
    "eusw1": ("europe-southwest1", "西班牙·马德里"),
    "mew1": ("me-west1", "以色列·特拉维夫"),
    "mec1": ("me-central1", "卡塔尔·多哈"),
}

GCP_FULL_REGION_LABELS: dict[str, str] = {
    full: label for full, label in GCP_SHORT_REGION_MAP.values()
}

COUNTRY_LABELS: dict[str, str] = {
    "US": "美国",
    "CA": "加拿大",
    "TW": "台湾",
    "JP": "日本",
    "SG": "新加坡",
    "KR": "韩国",
    "HK": "香港",
    "GB": "英国",
    "UK": "英国",
    "DE": "德国",
    "NL": "荷兰",
    "FR": "法国",
    "AU": "澳大利亚",
    "IN": "印度",
    "BR": "巴西",
    "CN": "中国大陆",
    "MY": "马来西亚",
    "ID": "印度尼西亚",
    "TH": "泰国",
    "VN": "越南",
    "PH": "菲律宾",
    "CH": "瑞士",
    "SE": "瑞典",
    "FI": "芬兰",
    "IE": "爱尔兰",
    "IT": "意大利",
    "ES": "西班牙",
    "PL": "波兰",
    "MX": "墨西哥",
}

RESTRICTED_COLAB_COUNTRIES: frozenset[str] = frozenset({"CN", "HK", "RU", "BY", "CU", "IR", "KP", "SY"})

_ENDPOINT_CLUSTER_RE = re.compile(r"-s-([a-z]+[0-9]+)([a-z])[0-9]*-", re.IGNORECASE)
_COLAB_URL_REGION_RE = re.compile(r"\.([a-z0-9-]+)\.prod\.r\.colab\.dev", re.IGNORECASE)
_GL_PARAM_RE = re.compile(r"(?:[?&]gl=|ceid=)([A-Z]{2})\b")
_YT_GL_RE = re.compile(r'"GL":"([A-Z]{2})"')
_YT_CC_RE = re.compile(r'"countryCode":"([A-Z]{2})"')
_LOG_TS_LINE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", re.MULTILINE)
_MAX_LOG_TAIL_BYTES = 512 * 1024
_MAX_YT_PROBE_BYTES = 256 * 1024
_DARWIN_ROOT_ALIASES = (
    ("/var/", "/private/var/"),
    ("/tmp/", "/private/tmp/"),
    ("/etc/", "/private/etc/"),
)

_ERR_INVALID_PROXY = "代理地址格式无效或协议不受支持，请检查代理配置"
_ERR_MISSING_SOCKS = "当前 SOCKS 代理缺少依赖 socksio，请运行 uv sync 安装"
_ERR_PROXY_CONNECT = "无法连接到代理服务器，请检查代理是否正常运行"
_ERR_TIMEOUT = "探测 Google 出口超时，请检查代理连通性"
_ERR_NETWORK = "探测 Google 出口网络异常，请检查代理连通性"
_ERR_UNRECOGNIZED = "未能从 *.google.com 响应中识别出口国家（请检查代理连通性）"
_ERR_ONLY_YOUTUBE = "未能从 *.google.com 识别出口国家（仅检测到 YouTube 参考出口，分流规则可能不同）"


def _format_country_label(code: str) -> tuple[str, str]:
    if not code:
        return "未知", "未知"
    name = COUNTRY_LABELS.get(code, code)
    label = f"{name} ({code})" if name != code else name
    return name, label


def parse_colab_endpoint_region(endpoint: str, runtime_url: str = "") -> dict[str, str]:
    """Decode GCP region & human-friendly Chinese label from a Colab endpoint ID or runtime proxy URL."""
    region = ""
    zone = ""

    if runtime_url:
        url_m = _COLAB_URL_REGION_RE.search(runtime_url)
        if url_m:
            region = url_m.group(1).lower()

    ep = (endpoint or "").strip()
    m = _ENDPOINT_CLUSTER_RE.search(ep)
    if m:
        short_code = m.group(1).lower()
        zone_letter = m.group(2).lower()
        mapped = GCP_SHORT_REGION_MAP.get(short_code)
        if mapped:
            if not region:
                region = mapped[0]
            if mapped[0] == region:
                zone = f"{region}-{zone_letter}"

    if not region:
        return {"region": "", "zone": "", "region_label": ""}

    cn = GCP_FULL_REGION_LABELS.get(region, "")
    label = f"{cn} ({region})" if cn else region
    return {"region": region, "zone": zone, "region_label": label}


def redact_proxy_url(raw_url: str) -> str:
    """Strip any embedded credentials, path, and query from a proxy URL before displaying in API/UI."""
    url = (raw_url or "").strip()
    if not url:
        return ""
    try:
        parsed = urllib.parse.urlsplit(url)
        port = parsed.port
    except ValueError:
        return ""
    if not parsed.scheme or not parsed.hostname:
        return ""
    host = parsed.hostname
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    port_part = f":{port}" if port else ""
    return f"{parsed.scheme}://{host}{port_part}"


def _get_env_proxies(env: dict[str, str]) -> dict[str, str]:
    """Match CPython `urllib.request.getproxies_environment()` on an explicit env mapping."""
    proxies: dict[str, str] = {}
    for name, value in env.items():
        lower = name.lower()
        if value and lower.endswith("_proxy"):
            proxies[lower[:-6]] = value
    # Lowercase `_proxy` variables override uppercase (including clearing with an empty value).
    for name, value in env.items():
        if name.endswith("_proxy"):
            scheme = name[:-6].lower()
            if value:
                proxies[scheme] = value
            else:
                proxies.pop(scheme, None)
    return proxies


def _should_bypass_proxy(url: str, env: dict[str, str]) -> bool:
    """Match Requests' `should_bypass_proxies` semantics for `NO_PROXY` / OS bypass lists."""
    parsed = urllib.parse.urlsplit(url)
    hostname = (parsed.hostname or "").lower()
    if not hostname:
        return True

    no_proxy = env.get("no_proxy") or env.get("NO_PROXY")
    if no_proxy:
        # Match CPython urllib / Requests: only exact "*" (before splitting/stripping) is a global bypass.
        if no_proxy == "*":
            return True
        entries = [item.strip().lower() for item in no_proxy.split(",") if item.strip()]
        try:
            ip_obj = ipaddress.ip_address(hostname)
        except ValueError:
            ip_obj = None

        if ip_obj is not None:
            for entry in entries:
                try:
                    if "/" in entry and ip_obj in ipaddress.ip_network(entry, strict=False):
                        return True
                    if ip_obj == ipaddress.ip_address(entry.strip("[]")):
                        return True
                except ValueError:
                    continue
        else:
            # Match Requests: only include `:port` when explicitly present in `url`.
            host_with_port = f"{hostname}:{parsed.port}" if parsed.port else hostname
            for entry in entries:
                clean = entry.lstrip(".")
                if not clean:
                    continue
                if hostname == clean or host_with_port == clean:
                    return True
                suffix = f".{clean}"
                if hostname.endswith(suffix) or host_with_port.endswith(suffix):
                    return True

    has_non_no_proxy_env = any(
        val and key.lower().endswith("_proxy") and key.lower() != "no_proxy"
        for key, val in env.items()
    )
    if not has_non_no_proxy_env:
        try:
            return bool(urllib.request.proxy_bypass(hostname))
        except (TypeError, OSError):
            return False
    return False


def get_effective_https_proxy(url: str = COLAB_ROUTE_URL, env: dict[str, str] | None = None) -> str:
    """Resolve the active proxy for `url` using the CLI's effective env and Requests precedence."""
    effective_env = ensure_loopback_no_proxy(env)
    if _should_bypass_proxy(url, effective_env):
        return ""

    parsed = urllib.parse.urlsplit(url)
    scheme = (parsed.scheme or "https").lower()
    hostname = (parsed.hostname or "").lower()

    proxies = _get_env_proxies(effective_env)
    if not proxies:
        proxies = urllib.request.getproxies()

    candidate_keys = [f"{scheme}://{hostname}", scheme, f"all://{hostname}", "all"] if hostname else [scheme, "all"]
    raw = ""
    for key in candidate_keys:
        val = proxies.get(key)
        if val:
            raw = val.strip()
            break

    if raw and "://" not in raw:
        raw = f"http://{raw}"
    return raw


def fingerprint_proxy_url(raw_proxy: str) -> str:
    """Return a private SHA-256 digest of a resolved raw proxy URL (never exposed to clients)."""
    cleaned = (raw_proxy or "").strip()
    if not cleaned:
        return ""
    return hashlib.sha256(cleaned.encode("utf-8")).hexdigest()


def get_effective_proxy_fingerprint(url: str = COLAB_ROUTE_URL, env: dict[str, str] | None = None) -> str:
    """Return a private digest of the effective proxy configuration (never exposed to clients)."""
    return fingerprint_proxy_url(get_effective_https_proxy(url, env=env))


def _normalize_darwin_root_alias(path: Path) -> Path:
    if sys.platform != "darwin":
        return path
    raw = str(path)
    for prefix, target in _DARWIN_ROOT_ALIASES:
        if raw.startswith(prefix):
            return Path(target + raw[len(prefix) :])
    return path


def _read_regular_file_tail(path: Path, *, max_bytes: int = _MAX_LOG_TAIL_BYTES) -> bytes:
    """Safely read at most `max_bytes` from the tail of a regular file without following symlinks."""
    target = path if path.is_absolute() else (Path.cwd() / path)
    if ".." in target.parts or not target.name:
        return b""
    target = _normalize_darwin_root_alias(target)
    parts = target.parts
    if not parts or parts[0] != os.sep or len(parts) < 2:
        return b""

    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    file_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)

    dir_fd: int | None = None
    file_fd: int | None = None
    try:
        dir_fd = os.open(os.sep, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        for component in parts[1:-1]:
            next_fd = os.open(component, dir_flags, dir_fd=dir_fd)
            os.close(dir_fd)
            dir_fd = next_fd

        file_fd = os.open(parts[-1], file_flags, dir_fd=dir_fd)
        st = os.fstat(file_fd)
        if not stat.S_ISREG(st.st_mode):
            return b""

        truncated = False
        if st.st_size > max_bytes:
            os.lseek(file_fd, st.st_size - max_bytes, os.SEEK_SET)
            truncated = True

        chunks: list[bytes] = []
        remaining = max_bytes
        while remaining > 0:
            chunk = os.read(file_fd, min(65536, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)

        data = b"".join(chunks)
        if truncated:
            nl = data.find(b"\n")
            data = data[nl + 1 :] if nl != -1 else b""
        return data
    except OSError:
        return b""
    finally:
        if file_fd is not None:
            try:
                os.close(file_fd)
            except OSError:
                pass
        if dir_fd is not None:
            try:
                os.close(dir_fd)
            except OSError:
                pass


def _hardware_from_fields(accelerator: Any, variant: Any) -> str:
    accel = str(accelerator or "NONE").strip().upper()
    if accel not in ("", "NONE", "ACCELERATOR_UNSPECIFIED"):
        return accel
    var_str = str(variant or "").strip().upper()
    if variant == 1 or var_str in ("GPU", "VARIANT_GPU"):
        return "GPU"
    if variant == 2 or var_str in ("TPU", "VARIANT_TPU"):
        return "TPU"
    return "CPU"


def parse_recent_colab_allocations(log_path: Path | None = None, *, limit: int = 8) -> list[dict[str, str]]:
    """Read tail of `<COLAB_CLI_CONFIG_DIR>/colab.log` (read-only) to extract recent real GCP region allocations."""
    base_dir = Path(os.path.abspath(os.path.expanduser(os.environ.get("COLAB_CLI_CONFIG_DIR") or "~/.config/colab-cli")))
    path = log_path or (base_dir / "colab.log")
    raw_bytes = _read_regular_file_tail(path, max_bytes=_MAX_LOG_TAIL_BYTES)
    if not raw_bytes:
        return []
    raw_text = raw_bytes.decode("utf-8", errors="ignore")

    ts_offsets: list[int] = []
    ts_values: list[str] = []
    for m_ts in _LOG_TS_LINE_RE.finditer(raw_text):
        ts_offsets.append(m_ts.start())
        ts_values.append(m_ts.group(1))

    def _ts_at(pos: int) -> str:
        idx = bisect.bisect_right(ts_offsets, pos) - 1
        return ts_values[idx] if idx >= 0 else ""

    if '"assignments"' not in raw_text and '"runtimes"' not in raw_text:
        return []

    decoder = json.JSONDecoder()
    by_endpoint: dict[str, dict[str, str]] = {}

    pos = raw_text.find("{")
    while pos != -1:
        try:
            payload, end_pos = decoder.raw_decode(raw_text, pos)
        except ValueError:
            pos = raw_text.find("{", pos + 1)
            continue
        if not isinstance(payload, dict):
            pos = raw_text.find("{", end_pos)
            continue
        seen_at = _ts_at(pos)

        # 1) Tunnel API shape: {"assignments": [{"endpoint": ..., "accelerator": ..., "variant": ..., "runtimeProxyInfo": {"url": ...}}]}
        assignments = payload.get("assignments")
        if isinstance(assignments, list):
            for item in assignments:
                if not isinstance(item, dict):
                    continue
                ep = str(item.get("endpoint") or "").strip()
                if not ep:
                    continue
                proxy_info = item.get("runtimeProxyInfo")
                rt_url = str(proxy_info.get("url") or "") if isinstance(proxy_info, dict) else ""
                reg_info = parse_colab_endpoint_region(ep, rt_url)
                if not reg_info["region"]:
                    continue
                hw = _hardware_from_fields(item.get("accelerator"), item.get("variant"))
                by_endpoint.pop(ep, None)
                by_endpoint[ep] = {
                    "endpoint": ep,
                    "hardware": hw,
                    "region": reg_info["region"],
                    "zone": reg_info["zone"],
                    "region_label": reg_info["region_label"],
                    "seen_at": seen_at,
                }

        # 2) Public API shape: {"runtimes": [{"name": "runtimes/...", "connectionInfo": {"endpoint": ..., "url": ...}, "runtimeSpec": {"variant": ..., "accelerator": ...}}]}
        runtimes = payload.get("runtimes")
        if isinstance(runtimes, list):
            for item in runtimes:
                if not isinstance(item, dict):
                    continue
                conn = item.get("connectionInfo") if isinstance(item.get("connectionInfo"), dict) else {}
                spec = item.get("runtimeSpec") if isinstance(item.get("runtimeSpec"), dict) else {}
                ep = str(conn.get("endpoint") or "").strip()
                if not ep:
                    name = str(item.get("name") or "").strip()
                    ep = name.removeprefix("runtimes/") if name else ""
                if not ep:
                    continue
                rt_url = str(conn.get("url") or "")
                reg_info = parse_colab_endpoint_region(ep, rt_url)
                if not reg_info["region"]:
                    continue
                hw = _hardware_from_fields(spec.get("accelerator"), spec.get("variant"))
                by_endpoint.pop(ep, None)
                by_endpoint[ep] = {
                    "endpoint": ep,
                    "hardware": hw,
                    "region": reg_info["region"],
                    "zone": reg_info["zone"],
                    "region_label": reg_info["region_label"],
                    "seen_at": seen_at,
                }

        pos = raw_text.find("{", end_pos)

    recent_items = list(by_endpoint.values())[-max(1, limit) :]
    recent_items.reverse()
    return recent_items


_PROBE_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
}


def _probe_google_country_code(client: httpx.Client) -> tuple[str, str, int | None, str | None]:
    """Probe `*.google.com` ONLY (same proxy rule group as `colab.research.google.com`) for exit country."""
    last_error: str | None = None
    for url, source_name in (
        ("https://news.google.com/", "news.google.com"),
        ("https://news.google.com/rss", "news.google.com/rss"),
    ):
        t0 = time.perf_counter()
        try:
            resp = client.get(url, headers=_PROBE_HEADERS, follow_redirects=False)
            latency_ms = int((time.perf_counter() - t0) * 1000)
            loc = resp.headers.get("location") or ""
            m = _GL_PARAM_RE.search(loc)
            if m:
                return m.group(1).upper(), source_name, latency_ms, None
        except httpx.ProxyError:
            return "", "", None, _ERR_PROXY_CONNECT
        except httpx.TimeoutException:
            last_error = _ERR_TIMEOUT
        except httpx.InvalidURL:
            return "", "", None, _ERR_INVALID_PROXY
        except (httpx.HTTPError, OSError):
            last_error = _ERR_NETWORK
    return "", "", None, last_error


def _probe_youtube_country_code(client: httpx.Client) -> tuple[str, int | None]:
    """Secondary observation on `youtube.com` (kept separate from `*.google.com` because split routing can differ)."""
    t0 = time.perf_counter()
    try:
        with client.stream("GET", "https://www.youtube.com/", headers=_PROBE_HEADERS, follow_redirects=True) as resp:
            chunks: list[bytes] = []
            read_bytes = 0
            for chunk in resp.iter_bytes():
                chunks.append(chunk)
                read_bytes += len(chunk)
                if read_bytes >= _MAX_YT_PROBE_BYTES:
                    break
            latency_ms = int((time.perf_counter() - t0) * 1000)
            snippet = b"".join(chunks).decode("utf-8", errors="ignore")
            m = _YT_GL_RE.search(snippet) or _YT_CC_RE.search(snippet)
            if m:
                return m.group(1).upper(), latency_ms
    except (httpx.HTTPError, OSError):
        pass
    return "", None


def detect_google_proxy_route(
    *,
    timeout: float = 5.0,
    transport: httpx.BaseTransport | None = None,
    log_path: Path | None = None,
    proxy_url_override: str | None = None,
) -> dict[str, Any]:
    """Inspect active proxy routing for `*.google.com` + recent real Colab GCP allocations (0 CCU, read-only)."""
    raw_proxy = get_effective_https_proxy(COLAB_ROUTE_URL) if proxy_url_override is None else proxy_url_override.strip()
    safe_proxy = redact_proxy_url(raw_proxy)

    country_code = ""
    probe_source = ""
    latency_ms: int | None = None
    probe_error: str | None = None
    youtube_country_code = ""
    youtube_latency_ms: int | None = None

    client_kwargs: dict[str, Any] = {"timeout": timeout, "trust_env": False}
    if transport is not None:
        client_kwargs["transport"] = transport
    elif raw_proxy:
        client_kwargs["proxy"] = raw_proxy

    try:
        with httpx.Client(**client_kwargs) as client:
            country_code, probe_source, latency_ms, google_err = _probe_google_country_code(client)
            if not country_code:
                if google_err in (_ERR_PROXY_CONNECT, _ERR_INVALID_PROXY):
                    probe_error = google_err
                else:
                    youtube_country_code, youtube_latency_ms = _probe_youtube_country_code(client)
                    if youtube_country_code:
                        probe_error = _ERR_ONLY_YOUTUBE
                    else:
                        probe_error = google_err or _ERR_UNRECOGNIZED
    except (httpx.InvalidURL, ValueError):
        probe_error = _ERR_INVALID_PROXY
    except ImportError:
        probe_error = _ERR_MISSING_SOCKS
    except httpx.ProxyError:
        probe_error = _ERR_PROXY_CONNECT
    except httpx.TimeoutException:
        probe_error = _ERR_TIMEOUT
    except (httpx.HTTPError, OSError):
        probe_error = _ERR_NETWORK

    country_name, country_label = _format_country_label(country_code)
    yt_country_name, yt_country_label = _format_country_label(youtube_country_code)
    restricted = country_code in RESTRICTED_COLAB_COUNTRIES

    recent_allocs = parse_recent_colab_allocations(log_path=log_path, limit=8)
    recent_regions: list[str] = []
    for item in recent_allocs:
        reg = item["region"]
        if reg and reg not in recent_regions:
            recent_regions.append(reg)

    if restricted:
        warning = (
            f"当前 Google 出口为 {country_label}，该地区可能受 Colab/Google AI 区域限制，"
            "建议在代理软件中将 *.google.com 切换至美国、台湾、日本、新加坡或加拿大节点。"
        )
    else:
        warning = None

    return {
        "ok": bool(country_code),
        "checked_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "proxy_enabled": bool(raw_proxy),
        "proxy_url": safe_proxy,
        "google_country_code": country_code,
        "google_country_name": country_name,
        "google_country_label": country_label,
        "probe_source": probe_source,
        "latency_ms": latency_ms,
        "youtube_country_code": youtube_country_code,
        "youtube_country_name": yt_country_name if youtube_country_code else "",
        "youtube_country_label": yt_country_label if youtube_country_code else "",
        "youtube_latency_ms": youtube_latency_ms,
        "restricted_region": restricted,
        "warning": warning,
        "probe_error": probe_error,
        "scheduling_mode": "global_gcp_pool",
        "scheduling_summary": "Colab 为全球 GCP 共享池跨区调度（不锁代理国家）；换代理只影响连接延迟，开卡后卡片会显示实际落地机房。",
        "auto_refresh_sec": 15,
        "recent_regions": recent_regions[:5],
        "recent_allocations": recent_allocs,
        "env_proxy_set": bool(
            os.getenv("HTTPS_PROXY")
            or os.getenv("https_proxy")
            or os.getenv("ALL_PROXY")
            or os.getenv("all_proxy")
        ),
    }
