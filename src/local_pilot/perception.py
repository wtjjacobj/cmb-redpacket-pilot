"""L0/L1 Perception: Native Apple Vision OCR (ocrmac) + Android UI XML + Gray-button detector
+ Set-of-Mark (SoM) 720p visual annotator."""

from __future__ import annotations

import colorsys
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional

from PIL import Image, ImageDraw, ImageFont

from .schemas import PerceptionFrame, UIElement


def compute_dhash(img: Image.Image, hash_size: int = 8) -> str:
    """Fast perceptual difference hash (64-bit hex) for dedup & stall detection."""
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    pixels = list(gray.getdata())
    bits = []
    for row in range(hash_size):
        offset = row * (hash_size + 1)
        for col in range(hash_size):
            bits.append(1 if pixels[offset + col] > pixels[offset + col + 1] else 0)
    val = 0
    for b in bits:
        val = (val << 1) | b
    return f"{val:016x}"


def hamming_distance_hex(h1: str, h2: str) -> int:
    if not h1 or not h2 or len(h1) != len(h2):
        return 64
    return (int(h1, 16) ^ int(h2, 16)).bit_count()


def _detect_region_grayed_out(img: Image.Image, bbox_px: tuple[int, int, int, int]) -> bool:
    """Check whether a button/banner surrounding bbox is low-saturation & light-colored
    (e.g., CMB '浅色奖品已抢光' disabled CTA)."""
    w, h = img.size
    x1, y1, x2, y2 = bbox_px
    pad_x = max(6, int((x2 - x1) * 0.15))
    pad_y = max(4, int((y2 - y1) * 0.25))
    cx1 = max(0, x1 - pad_x)
    cy1 = max(0, y1 - pad_y)
    cx2 = min(w, x2 + pad_x)
    cy2 = min(h, y2 + pad_y)
    if cx2 - cx1 < 4 or cy2 - cy1 < 4:
        return False

    crop = img.crop((cx1, cy1, cx2, cy2)).convert("RGB")
    crop.thumbnail((32, 32))
    pixels = list(crop.getdata())
    if not pixels:
        return False

    sats = []
    vals = []
    for r, g, b in pixels:
        _, s, v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
        sats.append(s)
        vals.append(v)
    mean_s = sum(sats) / len(sats)
    mean_v = sum(vals) / len(vals)
    vals.sort()
    # Check darkest 5% foreground ink pixels: crisp dark text on white pill (v_p5 < 0.36) is ENABLED, not grayed out!
    p5_v = vals[max(0, int(len(vals) * 0.05))]
    # True disabled gray button: low saturation, mid-to-high background brightness, AND washed-out gray text (no dark ink)
    return mean_s < 0.16 and 0.55 <= mean_v <= 0.94 and p5_v >= 0.40


def run_ocrmac(image_path: str | Path) -> list[tuple[str, float, tuple[int, int, int, int]]]:
    """Run OCR and return (text, conf, (x1, y1, x2, y2)).

    Uses native Apple Vision OCR (`ocrmac`) on macOS when available, and automatically
    falls back to cross-platform `rapidocr_onnxruntime` on Linux VPS / Docker / Windows.
    """
    out = []
    try:
        from ocrmac import ocrmac

        ocr = ocrmac.OCR(
            str(image_path),
            framework="vision",
            recognition_level="accurate",
            language_preference=["zh-Hans", "en-US"],
            confidence_threshold=0.25,
        )
        raw = ocr.recognize(px=True)
        for text, conf, bbox in raw:
            t = (text or "").strip()
            if not t:
                continue
            x1, y1, x2, y2 = [int(round(v)) for v in bbox]
            if x2 <= x1 or y2 <= y1:
                continue
            out.append((t, float(conf), (x1, y1, x2, y2)))
    except Exception:
        try:
            from rapidocr_onnxruntime import RapidOCR

            global _RAPID_OCR_ENGINE
            if "_RAPID_OCR_ENGINE" not in globals() or _RAPID_OCR_ENGINE is None:
                _RAPID_OCR_ENGINE = RapidOCR()
            res, _ = _RAPID_OCR_ENGINE(str(image_path))
            for item in res or []:
                poly, text, conf = item[0], (item[1] or "").strip(), float(item[2])
                if not text or conf < 0.25:
                    continue
                xs = [int(round(pt[0])) for pt in poly]
                ys = [int(round(pt[1])) for pt in poly]
                x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
                if x2 > x1 and y2 > y1:
                    out.append((text, conf, (x1, y1, x2, y2)))
        except Exception:
            out = []
    # Sort top-to-bottom, left-to-right (row bucket = 24px)
    out.sort(key=lambda item: (item[2][1] // 24, item[2][0]))
    return out


_BOUNDS_RE = re.compile(r"\[(\d+),(\d+)\]\[(\d+),(\d+)\]")


def parse_uiautomator_xml(xml_str: str) -> list[tuple[str, tuple[int, int, int, int], bool]]:
    """Extract clickable/labeled Android UI nodes from uiautomator dump XML."""
    if not xml_str or "<hierarchy" not in xml_str:
        return []
    try:
        root = ET.fromstring(xml_str)
    except Exception:
        return []
    nodes = []
    for elem in root.iter("node"):
        bounds = elem.attrib.get("bounds", "")
        m = _BOUNDS_RE.match(bounds)
        if not m:
            continue
        x1, y1, x2, y2 = map(int, m.groups())
        if x2 - x1 < 12 or y2 - y1 < 12:
            continue
        clickable = elem.attrib.get("clickable") == "true"
        text = (elem.attrib.get("text") or "").strip()
        desc = (elem.attrib.get("content-desc") or "").strip()
        label = text or desc
        if not clickable and not label:
            continue
        # Skip huge full-screen containers without text
        if not label and (x2 - x1) * (y2 - y1) > 400_000:
            continue
        if not label:
            rid = (elem.attrib.get("resource-id") or "").split("/")[-1]
            label = f"<{rid or 'button'}>"
        nodes.append((label, (x1, y1, x2, y2), clickable))
    return nodes


def _bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(area_a + area_b - inter)


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNSMono.ttf",
    ):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def render_som_image(
    orig_img: Image.Image,
    elements: list[UIElement],
    out_path: str | Path,
    max_width: int = 720,
) -> Path:
    """Render 720p Set-of-Mark annotated image with high-contrast [id] badges."""
    w, h = orig_img.size
    scale = min(1.0, float(max_width) / float(max(1, w)))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    canvas = orig_img.convert("RGB").resize((new_w, new_h), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(canvas)
    font = _load_font(max(13, int(round(new_w * 0.022))))

    for el in elements:
        x1 = int(round(el.bbox_px[0] * scale))
        y1 = int(round(el.bbox_px[1] * scale))
        x2 = int(round(el.bbox_px[2] * scale))
        y2 = int(round(el.bbox_px[3] * scale))

        box_color = (128, 128, 128) if el.is_grayed_out else (255, 59, 48)
        draw.rectangle([x1, y1, x2, y2], outline=box_color, width=2)

        tag = str(el.id)
        tb = draw.textbbox((0, 0), tag, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        bx1 = max(0, min(new_w - tw - 6, x1))
        by1 = max(0, y1 - th - 4)
        bx2 = min(new_w, bx1 + tw + 6)
        by2 = min(new_h, by1 + th + 4)

        draw.rectangle([bx1, by1, bx2, by2], fill=box_color)
        draw.text((bx1 + 3, by1 + 1), tag, fill=(255, 255, 255), font=font)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=84, optimize=True)
    return out_path


def perceive_screenshot(
    image_path: str | Path,
    som_out_path: str | Path,
    ui_xml: str = "",
    activity_name: str = "",
    max_width: int = 720,
    max_elements: int = 85,
) -> PerceptionFrame:
    """Full L0 + L1 perception pipeline on a single phone screenshot."""
    t0 = time.perf_counter()
    image_path = Path(image_path)
    orig_img = Image.open(image_path).convert("RGB")
    w, h = orig_img.size
    phash = compute_dhash(orig_img)

    ocr_items = run_ocrmac(image_path)
    ui_nodes = parse_uiautomator_xml(ui_xml)

    # Merge OCR boxes + unique clickable UI nodes (e.g., icon-only close 'X' buttons)
    raw_entries: list[tuple[str, tuple[int, int, int, int], str, float, bool]] = []
    for text, conf, bbox in ocr_items:
        raw_entries.append((text, bbox, "ocr", conf, True))

    for label, bbox, clickable in ui_nodes:
        # Only add UI node if not heavily overlapping an existing OCR box
        if any(_bbox_iou(bbox, ex[1]) > 0.45 for ex in raw_entries):
            continue
        # Keep icon-only clickable buttons (like close X) or short labeled buttons
        bw, bh = bbox[2] - bbox[0], bbox[3] - bbox[1]
        if clickable and bw <= int(w * 0.45) and bh <= int(h * 0.18):
            raw_entries.append((label, bbox, "ui", 1.0, True))

    # Sort top-to-bottom, left-to-right and cap count
    raw_entries.sort(key=lambda item: (item[1][1] // 24, item[1][0]))
    raw_entries = raw_entries[:max_elements]

    elements: list[UIElement] = []
    gray_check_keywords = ("抢光", "已参与", "已完成", "请先完成", "抽奖", "领取", "竞猜")
    for idx, (text, bbox, src, conf, clickable) in enumerate(raw_entries, start=1):
        cx = (bbox[0] + bbox[2]) // 2
        cy = (bbox[1] + bbox[3]) // 2
        nx = max(0, min(1000, int(round(cx * 1000.0 / max(1, w)))))
        ny = max(0, min(1000, int(round(cy * 1000.0 / max(1, h)))))
        check_gray = any(k in text for k in gray_check_keywords)
        is_gray = _detect_region_grayed_out(orig_img, bbox) if check_gray else False
        elements.append(
            UIElement(
                id=idx,
                text=text,
                bbox_px=bbox,
                center_px=(cx, cy),
                center_norm=(nx, ny),
                source=src,
                confidence=conf,
                is_grayed_out=is_gray,
                clickable=clickable,
            )
        )

    som_path = render_som_image(orig_img, elements, som_out_path, max_width=max_width)
    full_ocr = "\n".join(el.text for el in elements if el.source == "ocr")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return PerceptionFrame(
        image_path=str(image_path),
        som_image_path=str(som_path),
        width=w,
        height=h,
        elements=elements,
        full_ocr_text=full_ocr,
        phash=phash,
        activity_name=activity_name,
        ocr_elapsed_ms=round(elapsed_ms, 1),
    )
