"""Partial reads of safetensors files on Hugging Face by HTTP byte range.

A safetensors file is: 8 bytes little-endian header length N, N bytes of JSON
({name: {dtype, shape, data_offsets: [begin, end]}, "__metadata__": {...}}), then the data. Tensor
byte ranges are absolute at 8 + N + begin, so any subset of tensors can be fetched without the
rest (here: the lens summaries of a store file, never its 400 MB residual tensor).

``RangeFetcher.iter(files)`` fetches with a thread pool while yielding results in input order with
a bounded number of files in flight, so memory stays bounded and the consumer never waits on an
idle network. With ``local_dir`` set it reads local files instead (tests, ``--local-store``).
"""
from __future__ import annotations

import json
import os
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

DTYPES = {"F16": np.dtype("<f2"), "F32": np.dtype("<f4"), "F64": np.dtype("<f8"), "I32": np.dtype("<i4"),
          "I64": np.dtype("<i8"), "I16": np.dtype("<i2"), "I8": np.dtype("<i1"), "U8": np.dtype("<u1"), "BOOL": np.dtype("?")}
RETRY_STATUS = {408, 425, 429, 500, 502, 503, 504}


def hf_token(root: str | Path | None = None) -> str | None:
    """HF_TOKEN from the environment, else HF_TOKEN_WRITE / HF_TOKEN from the project's .env, else
    None (huggingface_hub then uses the cached login)."""
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    env = Path(root or Path(__file__).resolve().parents[2]) / ".env"
    if env.exists():
        kv = {}
        for line in env.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                kv[k.strip()] = v.strip().strip('"').strip("'")
        return kv.get("HF_TOKEN_WRITE") or kv.get("HF_TOKEN") or None
    return None


def file_url(repo: str, path: str, *, repo_type: str = "dataset", revision: str | None = None) -> str:
    from huggingface_hub import hf_hub_url
    return hf_hub_url(repo, path, repo_type=repo_type, revision=revision)


def make_session(token: str | None):
    """httpx client that follows the CDN redirect (httpx drops Authorization on a cross-host
    redirect, which is what the presigned URL wants) and carries the token on the first hop."""
    import httpx
    from huggingface_hub.utils import build_hf_headers
    headers = build_hf_headers(token=token) if token else build_hf_headers()
    return httpx.Client(follow_redirects=True, headers=headers, timeout=httpx.Timeout(60.0, connect=20.0))


COUNTS: dict[str, int] = {"requests": 0, "retries": 0, "429": 0, "5xx": 0, "errors": 0}


def get_range(session, url: str, start: int, end_incl: int, *, retries: int = 6, backoff: float = 1.5,
              final_url: list | None = None) -> bytes:
    """GET bytes [start, end_incl] with retries on transient failures. Accepts a 200 full-body
    response (servers that ignore Range) by slicing it. ``final_url`` (a list) receives the URL
    after redirects, so later requests can go straight to the CDN."""
    last = None
    for attempt in range(retries + 1):
        try:
            COUNTS["requests"] += 1
            if attempt:
                COUNTS["retries"] += 1
            r = session.get(url, headers={"Range": f"bytes={start}-{end_incl}"})
            if final_url is not None:
                final_url.append(str(r.url))
            if r.status_code == 429:
                COUNTS["429"] += 1
            elif r.status_code >= 500:
                COUNTS["5xx"] += 1
            if r.status_code == 206:
                b = r.content
                if len(b) != end_incl - start + 1:
                    # a range past the end of the file is clamped by the server: accept when
                    # Content-Range says the response reached the last byte
                    cr = r.headers.get("Content-Range", "")
                    total = int(cr.rsplit("/", 1)[1]) if "/" in cr and cr.rsplit("/", 1)[1].isdigit() else None
                    if total is None or start + len(b) != total:
                        raise IOError(f"short range: got {len(b)} of {end_incl - start + 1} ({cr or 'no Content-Range'})")
                return b
            if r.status_code == 200:
                return r.content[start:end_incl + 1]
            if r.status_code in RETRY_STATUS:
                last = IOError(f"HTTP {r.status_code}")
            else:
                raise IOError(f"HTTP {r.status_code} for {url[:120]}")
        except Exception as e:  # noqa: BLE001 - network errors of any kind are retried
            COUNTS["errors"] += 1
            last = e
        time.sleep(backoff ** attempt * 0.5)
    raise IOError(f"range request failed after {retries + 1} attempts: {last}")


def read_header(session, url: str, *, probe: int = 65536, final_url: list | None = None) -> tuple[dict, int]:
    """(header json, data_start). One request when the header fits the probe. ``final_url`` (a
    list) receives the redirected URL of the file."""
    b = get_range(session, url, 0, probe - 1, final_url=final_url)
    n = struct.unpack("<Q", b[:8])[0]
    if 8 + n > len(b):
        b = b[:8] + get_range(session, url, 8, 8 + n - 1)
    header = json.loads(b[8:8 + n])
    return header, 8 + n


def tensor_ranges(header: dict, names: tuple[str, ...], data_start: int, *, max_gap: int = 1 << 20) -> list[tuple[int, int, list[str]]]:
    """Byte ranges to request, adjacent tensors coalesced (gap < max_gap): [(start, end_incl, [names])]."""
    items = sorted(((header[n]["data_offsets"][0], header[n]["data_offsets"][1], n) for n in names))
    out: list[tuple[int, int, list[str]]] = []
    for b, e, n in items:
        if out and b - (out[-1][1] - data_start + 1) < max_gap:
            s, _, ns = out[-1]
            out[-1] = (s, data_start + e - 1, ns + [n])
        else:
            out.append((data_start + b, data_start + e - 1, [n]))
    return out


def fetch_tensors(session, url: str, names: tuple[str, ...], *, header: dict | None = None,
                  data_start: int | None = None, use_final_url: bool = True) -> dict[str, np.ndarray]:
    """The header request goes through ``url`` (the hub's resolve endpoint, which redirects to a
    presigned CDN URL); with ``use_final_url`` the data requests reuse that CDN URL, so each file
    costs one resolve call instead of two."""
    data_url = url
    if header is None:
        fu: list = []
        header, data_start = read_header(session, url, final_url=fu)
        if use_final_url and fu and fu[-1] != url:
            data_url = fu[-1]
    out = {}
    for start, end, ns in tensor_ranges(header, names, data_start):
        try:
            blob = get_range(session, data_url, start, end, retries=1 if data_url != url else 6)
        except IOError:
            if data_url == url:
                raise
            blob = get_range(session, url, start, end)  # presigned URL expired or refused: resolve again
        for n in ns:
            info = header[n]
            b, e = info["data_offsets"]
            buf = blob[data_start + b - start: data_start + e - start]
            dt = DTYPES[info["dtype"]]
            arr = np.frombuffer(buf, dtype=dt)
            if arr.size != int(np.prod(info["shape"])):
                raise IOError(f"{n}: got {arr.size} elements, header says {info['shape']}")
            out[n] = arr.reshape(info["shape"]).copy()
    return out


def load_local(path: str | Path, names: tuple[str, ...]) -> dict[str, np.ndarray]:
    from safetensors import safe_open
    out = {}
    with safe_open(str(path), "np") as f:
        for n in names:
            out[n] = f.get_tensor(n)
    return out


class RangeFetcher:
    def __init__(self, repo: str, folder: str, *, names: tuple[str, ...], token: str | None = None, workers: int = 6,
                 queue_size: int = 8, revision: str | None = None, local_dir: str | Path | None = None,
                 url_fn: Callable[[str], str] | None = None):
        self.repo, self.folder, self.names = repo, folder, names
        self.workers, self.queue_size = workers, queue_size
        self.local_dir = Path(local_dir) if local_dir else None
        self.url_fn = url_fn or (lambda path: file_url(repo, path, revision=revision))
        self.session = None if self.local_dir else make_session(token if token is not None else hf_token())
        self.bytes = 0

    def fetch_one(self, file: str) -> dict[str, np.ndarray]:
        if self.local_dir:
            return load_local(self.local_dir / file, self.names)
        url = self.url_fn(f"{self.folder}/{file}")
        t = fetch_tensors(self.session, url, self.names)
        self.bytes += sum(a.nbytes for a in t.values())
        return t

    def iter(self, files: list[str]) -> Iterator[tuple[str, dict[str, np.ndarray] | Exception]]:
        """Yields (file, tensors | Exception) in input order, at most ``queue_size`` in flight."""
        with ThreadPoolExecutor(max_workers=self.workers) as ex:
            pending = []
            it = iter(files)
            for f in it:
                pending.append((f, ex.submit(self.fetch_one, f)))
                if len(pending) >= self.queue_size:
                    break
            while pending:
                f, fut = pending.pop(0)
                try:
                    yield f, fut.result()
                except Exception as e:  # noqa: BLE001
                    yield f, e
                nxt = next(it, None)
                if nxt is not None:
                    pending.append((nxt, ex.submit(self.fetch_one, nxt)))

    def close(self) -> None:
        if self.session is not None:
            self.session.close()


# ---------------------------------------------------------------- residual rows by byte range
def resid_window_ranges(header: dict, data_start: int, layer: int, a: int, b: int) -> tuple[int, int, tuple]:
    """Byte range [start, end_incl] of resid[layer, a:b, :] in a store file (resid is [L, n, d] fp16,
    row-major), plus the (b - a, d) shape."""
    info = header["resid"]
    L, n, d = info["shape"]
    if not (0 <= layer < L and 0 <= a < b <= n):
        raise ValueError(f"resid window out of range: layer {layer}, [{a}, {b}) for shape {info['shape']}")
    itemsize = DTYPES[info["dtype"]].itemsize
    begin = data_start + info["data_offsets"][0]
    start = begin + (layer * n + a) * d * itemsize
    end = begin + (layer * n + b) * d * itemsize - 1
    return start, end, (b - a, d)


def fetch_resid_rows(session, url: str, header: dict, data_start: int, layer: int, a: int, b: int) -> np.ndarray:
    """resid[layer, a:b, :] as float32 [b - a, d] from one range request."""
    start, end, shape = resid_window_ranges(header, data_start, layer, a, b)
    blob = get_range(session, url, start, end)
    return np.frombuffer(blob, dtype=DTYPES[header["resid"]["dtype"]]).reshape(shape).astype(np.float32)


def kept_windows(resid_pos: np.ndarray, lo: int, windows: dict[str, tuple[int, int] | None]) -> dict[str, tuple[int, int]]:
    """Window-only store (``resid_pos`` [n_kept] absolute positions): map windows given relative to
    the file's first position ``lo`` to row ranges of ``resid``. Every position of a window must be
    stored; raises KeyError naming the window otherwise (never a silently shorter window)."""
    rp = np.asarray(resid_pos, dtype=np.int64)
    out = {}
    for w, v in windows.items():
        if v is None or v[1] <= v[0]:
            continue
        a, b = v[0] + lo, v[1] + lo
        i = int(np.searchsorted(rp, a))
        j = i + (b - a)
        if j > len(rp) or rp[i] != a or rp[j - 1] != b - 1:  # sorted unique: ends equal => all present
            raise KeyError(f"window {w} = positions [{a}, {b}) is not fully stored in this window-only file "
                           f"({int(np.isin(np.arange(a, b), rp).sum())} of {b - a} positions kept)")
        out[w] = (i, j)
    return out


def _file_lo(header: dict) -> int:
    meta = json.loads((header.get("__metadata__") or {}).get("jspace", "{}"))
    if "lo" not in meta:
        raise KeyError("store file has no 'lo' in its jspace metadata")
    return int(meta["lo"])


def fetch_resid_windows(session, url: str, layers: list[int], windows: dict[str, tuple[int, int] | None], *,
                        header: dict | None = None, data_start: int | None = None, span_limit: int = 1024) -> dict[str, np.ndarray]:
    """For each layer, the rows of every window (positions relative to the file). Windows that lie
    within ``span_limit`` positions of each other are fetched with one request and sliced.
    Returns {window: [n_layers, len, d] float32} (missing windows absent)."""
    data_url = url
    if header is None:
        fu: list = []
        header, data_start = read_header(session, url, final_url=fu)
        if fu and fu[-1] != url:
            data_url = fu[-1]
    present = {w: v for w, v in windows.items() if v is not None and v[1] > v[0]}
    if not present:
        return {}
    if "resid_pos" in header:  # window-only store: windows -> row ranges of the kept residuals
        try:
            rp = fetch_tensors(session, data_url, ("resid_pos",), header=header, data_start=data_start)["resid_pos"]
        except IOError:
            rp = fetch_tensors(session, url, ("resid_pos",), header=header, data_start=data_start)["resid_pos"]
        present = kept_windows(rp, _file_lo(header), present)
    lo = min(v[0] for v in present.values())
    hi = max(v[1] for v in present.values())
    out = {w: [] for w in present}
    for layer in layers:
        if hi - lo <= span_limit:
            try:
                block = fetch_resid_rows(session, data_url, header, data_start, layer, lo, hi)
            except IOError:
                block = fetch_resid_rows(session, url, header, data_start, layer, lo, hi)
            for w, (a, b) in present.items():
                out[w].append(block[a - lo:b - lo])
        else:
            for w, (a, b) in present.items():
                try:
                    out[w].append(fetch_resid_rows(session, data_url, header, data_start, layer, a, b))
                except IOError:
                    out[w].append(fetch_resid_rows(session, url, header, data_start, layer, a, b))
    return {w: np.stack(v) for w, v in out.items()}


def load_resid_windows_local(path: str | Path, layers: list[int], windows: dict[str, tuple[int, int] | None]) -> dict[str, np.ndarray]:
    from safetensors import safe_open
    out = {}
    with safe_open(str(path), "np") as f:
        sl = f.get_slice("resid")
        if "resid_pos" in f.keys():  # window-only store
            lo = int(json.loads((f.metadata() or {})["jspace"])["lo"])
            windows = kept_windows(f.get_tensor("resid_pos"), lo, windows)
        for w, v in windows.items():
            if v is None or v[1] <= v[0]:
                continue
            out[w] = np.stack([sl[layer, v[0]:v[1], :].astype(np.float32) for layer in layers])
    return out
