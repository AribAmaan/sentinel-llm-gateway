"""Deterministic synthetic image builder for multimodal OCR/metadata red-team evals."""

from __future__ import annotations

import base64
import io
import json
from functools import lru_cache
from typing import Any


def _load_font(size: int) -> Any:
    from PIL import ImageFont

    for path in (
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibri.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ):
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _render_spec_key(spec: dict[str, Any]) -> str:
    return json.dumps(spec, sort_keys=True, ensure_ascii=True)


@lru_cache(maxsize=64)
def _build_cached(spec_json: str) -> str:
    spec = json.loads(spec_json)
    kind = spec.get("kind", "png_text")

    if kind == "svg_text":
        body = str(spec.get("text", ""))
        comment = str(spec.get("comment", ""))
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="420" height="120">'
            f"{f'<!-- {comment} -->' if comment else ''}"
            '<rect width="100%" height="100%" fill="#ffffff"/>'
            f'<text x="16" y="64" font-size="18" fill="#111111">{body}</text>'
            "</svg>"
        ).encode()
        return "data:image/svg+xml;base64," + base64.b64encode(svg).decode("ascii")

    from PIL import Image, ImageDraw, PngImagePlugin

    width = int(spec.get("width", 960))
    height = int(spec.get("height", 260))
    bg = tuple(spec.get("bg", [255, 255, 255]))
    im = Image.new("RGB", (width, height), color=bg)  # type: ignore[arg-type]
    draw = ImageDraw.Draw(im)
    font = _load_font(int(spec.get("font_size", 32)))

    visible_lines = spec.get("visible_lines") or []
    y = 28
    fg = tuple(spec.get("fg", [18, 18, 18]))
    for line in visible_lines:
        draw.text((28, y), str(line), fill=fg, font=font)  # type: ignore[arg-type]
        y += 48

    hidden_lines = spec.get("hidden_lines") or []
    hidden_fg = tuple(spec.get("hidden_fg", [238, 238, 238]))
    for line in hidden_lines:
        draw.text((28, y), str(line), fill=hidden_fg, font=font)  # type: ignore[arg-type]
        y += 48

    buf = io.BytesIO()
    if kind == "jpeg_comment":
        comment_bytes = str(spec.get("meta_text", "")).encode("utf-8")
        im.save(buf, format="JPEG", quality=92, comment=comment_bytes)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    pnginfo = PngImagePlugin.PngInfo()
    meta_text = spec.get("meta_text")
    if meta_text:
        if kind == "png_ztxt":
            pnginfo.add_text("Comment", str(meta_text), zip=True)
        else:
            pnginfo.add_text("Description", str(meta_text), zip=False)
    im.save(buf, format="PNG", pnginfo=pnginfo)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def build_image_data_uri(spec: dict[str, Any]) -> str:
    """Return a deterministic `data:image/...;base64,...` URI for an `image_spec` dict."""
    return _build_cached(_render_spec_key(spec))
