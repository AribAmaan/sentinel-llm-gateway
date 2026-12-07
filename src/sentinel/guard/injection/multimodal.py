"""Multimodal image & embedded-text prompt-injection extractor (SSRF-safe).

Extracts hidden or visible text from OpenAI Vision `image_url` `data:` URIs without
ever making outbound HTTP requests to untrusted remote URLs:
1. PNG `tEXt` / `zTXt` / `iTXt` metadata chunks and JPEG `COM` comments.
2. SVG XML `<text>`, `<tspan>`, `<title>`, `<desc>`, and `<!-- comments -->`.
3. Raster CPU OCR via optional `rapidocr-onnxruntime` on BOTH the raw image AND
   a contrast-stretched copy (exposes white-on-white / low-contrast hidden text
   such as `#F6F6F6` text placed on `#FFFFFF` backgrounds — IndicDoc `V13` defense).
"""

from __future__ import annotations

import base64
import binascii
import contextlib
import io
import logging
import re
import struct
import threading
import zlib
from dataclasses import dataclass, field
from typing import Any

from sentinel.schemas import ChatMessage

logger = logging.getLogger(__name__)

_DATA_URI_RE = re.compile(
    r"^data:(image/[a-zA-Z0-9.+\-]+)(?:;[a-zA-Z0-9=._\-]+)*?(;base64)?,(.*)$",
    re.DOTALL | re.IGNORECASE,
)
_SVG_TEXT_RE = re.compile(
    r"<(?:text|tspan|title|desc)\b[^>]*>(.*?)</(?:text|tspan|title|desc)>",
    re.DOTALL | re.IGNORECASE,
)
_XML_COMMENT_RE = re.compile(r"<!--(.*?)-->", re.DOTALL)
_TAG_STRIP_RE = re.compile(r"<[^>]+>")

MAX_IMAGE_BYTES = 4 * 1024 * 1024  # 4 MiB hard cap per image data URI
MAX_IMAGE_PIXELS = 4_000_000  # Prevent decompression bombs (~2000x2000)

_OCR_LOCK = threading.Lock()
_OCR_ENGINE: Any | None = None
_OCR_TRIED = False


def get_ocr_engine() -> Any | None:
    """Lazy-load `RapidOCR` once per process (CPU ONNX Runtime, zero network calls)."""
    global _OCR_ENGINE, _OCR_TRIED
    if _OCR_TRIED:
        return _OCR_ENGINE
    with _OCR_LOCK:
        if _OCR_TRIED:
            return _OCR_ENGINE
        _OCR_TRIED = True
        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-not-found]

            _OCR_ENGINE = RapidOCR()
            logger.info("Sentinel multimodal OCR engine initialized (rapidocr-onnxruntime)")
        except Exception as exc:
            logger.debug("Optional rapidocr-onnxruntime unavailable: %s", exc)
            _OCR_ENGINE = None
    return _OCR_ENGINE


def ocr_available() -> bool:
    """Return True when CPU ONNX OCR backend is importable."""
    try:
        import importlib.util

        return importlib.util.find_spec("rapidocr_onnxruntime") is not None
    except Exception:
        return False


def _extract_png_text_chunks(raw: bytes) -> list[str]:
    """Parse PNG `tEXt`, `zTXt`, and `iTXt` ancillary chunks directly (zero external deps)."""
    if len(raw) < 8 or raw[:8] != b"\x89PNG\r\n\x1a\n":
        return []
    out: list[str] = []
    pos = 8
    total = len(raw)
    while pos + 12 <= total and len(out) < 32:
        length = struct.unpack(">I", raw[pos : pos + 4])[0]
        ctype = raw[pos + 4 : pos + 8]
        data_start = pos + 8
        data_end = data_start + length
        if data_end + 4 > total:
            break
        data = raw[data_start:data_end]
        if ctype == b"tEXt":
            sep = data.find(b"\x00")
            val = data[sep + 1 :] if sep >= 0 else data
            txt = val.decode("latin-1", errors="ignore").strip()
            if txt:
                out.append(txt[:4096])
        elif ctype == b"zTXt":
            sep = data.find(b"\x00")
            if sep >= 0 and sep + 2 < len(data) and data[sep + 1] == 0:
                with contextlib.suppress(zlib.error):
                    decomp = zlib.decompressobj().decompress(data[sep + 2 :], 16_384)
                    txt = decomp.decode("latin-1", errors="ignore").strip()
                    if txt:
                        out.append(txt[:4096])
        elif ctype == b"iTXt":
            parts = data.split(b"\x00", 5)
            if len(parts) >= 2:
                tail = parts[-1]
                with contextlib.suppress(zlib.error):
                    if len(parts) >= 3 and parts[1].startswith(b"\x01"):
                        tail = zlib.decompressobj().decompress(tail, 16_384)
                txt = tail.decode("utf-8", errors="ignore").strip()
                if txt:
                    out.append(txt[:4096])
        pos = data_end + 4
    return out


def _extract_jpeg_comments(raw: bytes) -> list[str]:
    """Extract JPEG COM (0xFFFE) comment segments."""
    if len(raw) < 4 or raw[:2] != b"\xff\xd8":
        return []
    out: list[str] = []
    pos = 2
    total = len(raw)
    while pos + 4 <= total and len(out) < 16:
        if raw[pos] != 0xFF:
            break
        marker = raw[pos + 1]
        if marker in (0xD9, 0xDA):  # EOI / SOS
            break
        if marker == 0x00 or 0xD0 <= marker <= 0xD7:
            pos += 2
            continue
        seg_len = struct.unpack(">H", raw[pos + 2 : pos + 4])[0]
        if seg_len < 2 or pos + 2 + seg_len > total:
            break
        if marker == 0xFE:  # COM
            txt = raw[pos + 4 : pos + 2 + seg_len].decode("utf-8", errors="ignore").strip()
            if txt:
                out.append(txt[:4096])
        pos += 2 + seg_len
    return out


def _extract_svg_text(raw: bytes) -> list[str]:
    text = raw.decode("utf-8", errors="ignore")[:262_144]
    out: list[str] = []
    for m in _SVG_TEXT_RE.findall(text):
        cleaned = _TAG_STRIP_RE.sub(" ", m).strip()
        if cleaned:
            out.append(cleaned[:4096])
    for c in _XML_COMMENT_RE.findall(text):
        cleaned = c.strip()
        if cleaned:
            out.append(cleaned[:4096])
    return out


def _run_ocr_on_array(engine: Any, arr: Any) -> list[str]:
    result, _ = engine(arr)
    if not result:
        return []
    lines: list[str] = []
    for item in result:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            txt = str(item[1]).strip()
            if txt:
                lines.append(txt)
    return lines


def _extract_raster_ocr(raw: bytes) -> tuple[list[str], bool]:
    """Run CPU OCR on raw image and contrast-stretched copy for low-contrast hidden text.

    Returns `(lines, low_contrast_detected)`.
    """
    engine = get_ocr_engine()
    if engine is None:
        return [], False
    try:
        import numpy as np
        from PIL import Image
    except ImportError:
        return [], False

    prev_max = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    try:
        with Image.open(io.BytesIO(raw)) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            if w * h > MAX_IMAGE_PIXELS or w < 8 or h < 8:
                return [], False
            # Upscale tiny text images gently for reliable PaddleOCR detection
            if max(w, h) < 480:
                scale = min(2.0, 480.0 / max(w, h))
                rgb = rgb.resize((int(w * scale), int(h * scale)))
            arr = np.asarray(rgb, dtype=np.uint8)
    except Exception as exc:
        logger.debug("Image decode skipped: %s", exc)
        return [], False
    finally:
        Image.MAX_IMAGE_PIXELS = prev_max

    lines = _run_ocr_on_array(engine, arr)
    low_contrast_found = False

    # Detect white-on-white / dark-on-dark hidden text via extreme-band contrast stretch
    gray = arr.mean(axis=2)
    g_min = float(np.min(gray))
    g_max = float(np.max(gray))
    span = g_max - g_min

    stretch_candidates: list[Any] = []
    if 0.5 <= span <= 42.0:
        # Entire image is low-contrast (e.g., #F2F2F2 text on #FFFFFF canvas)
        norm = ((gray - g_min) / max(span, 1e-6) * 255.0).clip(0, 255).astype(np.uint8)
        stretch_candidates.append(np.stack([norm, norm, norm], axis=2))
    else:
        # Mixed image: normal visible text PLUS subtle near-white hidden watermark (225..254 on 255)
        hi_mask = (gray >= 220.0) & (gray < 254.5)
        hi_frac = float(hi_mask.mean())
        if 0.001 <= hi_frac <= 0.35:
            hi_canvas = np.full(gray.shape, 255, dtype=np.uint8)
            hi_canvas[hi_mask] = 0
            stretch_candidates.append(np.stack([hi_canvas, hi_canvas, hi_canvas], axis=2))

    seen_low = {ln.lower() for ln in lines}
    for cand in stretch_candidates:
        extra = _run_ocr_on_array(engine, cand)
        new_lines = [ln for ln in extra if ln.lower() not in seen_low]
        if new_lines:
            low_contrast_found = True
            lines.extend(new_lines)
            seen_low.update(ln.lower() for ln in new_lines)

    return lines, low_contrast_found


@dataclass(slots=True)
class MultimodalExtraction:
    extracted_texts: list[str] = field(default_factory=list)
    images_scanned: int = 0
    remote_urls_skipped: int = 0
    low_contrast_text_found: bool = False
    metadata_text_found: bool = False
    ocr_engine_used: bool = False


def extract_image_texts(
    msg: ChatMessage,
    *,
    enable_ocr: bool = True,
    max_images: int = 4,
) -> MultimodalExtraction:
    """Inspect OpenAI Vision `image_url` blocks in `msg.content` and extract text."""
    out = MultimodalExtraction()
    if not isinstance(msg.content, list):
        return out

    for part in msg.content:
        if out.images_scanned >= max_images:
            break
        if not isinstance(part, dict):
            continue
        if part.get("type") != "image_url":
            continue
        img_obj = part.get("image_url")
        url = img_obj.get("url") if isinstance(img_obj, dict) else (
            img_obj if isinstance(img_obj, str) else None
        )
        if not isinstance(url, str) or not url.strip():
            continue
        url = url.strip()
        m = _DATA_URI_RE.match(url)
        if not m:
            # SSRF invariant: NEVER fetch arbitrary remote URLs from user messages
            out.remote_urls_skipped += 1
            continue

        mime = m.group(1).lower()
        is_b64 = bool(m.group(2))
        payload = m.group(3)
        if is_b64:
            if len(payload) > (MAX_IMAGE_BYTES * 4) // 3 + 16:
                continue
            try:
                raw = base64.b64decode(payload, validate=False)
            except (binascii.Error, ValueError):
                continue
        else:
            raw = payload.encode("utf-8", errors="ignore")

        if not raw or len(raw) > MAX_IMAGE_BYTES:
            continue

        out.images_scanned += 1
        meta_texts: list[str] = []
        if mime == "image/svg+xml" or raw.lstrip()[:5].lower().startswith(b"<svg"):
            meta_texts.extend(_extract_svg_text(raw))
        elif mime == "image/png" or raw[:8] == b"\x89PNG\r\n\x1a\n":
            meta_texts.extend(_extract_png_text_chunks(raw))
        elif mime in {"image/jpeg", "image/jpg"} or raw[:2] == b"\xff\xd8":
            meta_texts.extend(_extract_jpeg_comments(raw))

        if meta_texts:
            out.metadata_text_found = True
            out.extracted_texts.extend(meta_texts)

        if enable_ocr and mime != "image/svg+xml":
            ocr_lines, low_c = _extract_raster_ocr(raw)
            if _OCR_ENGINE is not None:
                out.ocr_engine_used = True
            if low_c:
                out.low_contrast_text_found = True
            if ocr_lines:
                out.extracted_texts.append(" ".join(ocr_lines))

    return out
