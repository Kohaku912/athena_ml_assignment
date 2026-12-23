"""Render every PDF page to PNG and audit layout metrics (visual QA).

Outputs:
  outputs/preview/page_XX.png    raster renders at 110 dpi (ignored by git)
  outputs/tables/visual_audit.csv  per-page size/font/overflow/overlap metrics

Checks: page size 960x540 pt; no text block outside the page; max text bottom
<= 535 pt; no pairwise text-block overlap > 2 pt in both axes; at least one text
block and non-blank pixels on every page.
"""

from __future__ import annotations

import sys

import numpy as np
import pymupdf

from . import config as C

PREVIEW_DIR = C.OUT_DIR / "preview"
AUDIT_CSV = C.TAB_DIR / "visual_audit.csv"


def run(pdf_path=None) -> int:
    pdf_path = pdf_path or (C.SLIDE_DIR / "ETT_PoC_Report.pdf")
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    C.TAB_DIR.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(pdf_path)
    rows = []
    ok = True
    for i, page in enumerate(doc, 1):
        pix = page.get_pixmap(dpi=110, colorspace=pymupdf.csGRAY)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
        ink_ratio = float((img < 245).mean())
        png = PREVIEW_DIR / f"page_{i:02d}.png"
        page.get_pixmap(dpi=110).save(png)
        blocks = [b for b in page.get_text("blocks") if b[4].strip()]
        overlaps = 0
        for a in range(len(blocks)):
            for b in range(a + 1, len(blocks)):
                x0 = max(blocks[a][0], blocks[b][0])
                y0 = max(blocks[a][1], blocks[b][1])
                x1 = min(blocks[a][2], blocks[b][2])
                y1 = min(blocks[a][3], blocks[b][3])
                if x1 - x0 > 2 and y1 - y0 > 2:
                    overlaps += 1
        spans = [
            s
            for bl in page.get_text("dict")["blocks"]
            if bl["type"] == 0
            for ln in bl["lines"]
            for s in ln["spans"]
            if s["text"].strip()
        ]
        min_font = min((float(s["size"]) for s in spans), default=0.0)
        sizes = sorted({round(float(s["size"]), 1) for s in spans})
        max_y = max((float(b[3]) for b in blocks), default=0.0)
        off_page = sum(
            1 for b in blocks if b[3] > page.rect.height + 1 or b[2] > page.rect.width + 1
        )
        row_ok = (
            round(page.rect.width) == 960
            and round(page.rect.height) == 540
            and len(blocks) > 0
            and ink_ratio > 0.01
            and off_page == 0
            and max_y <= 535.0
            and overlaps == 0
        )
        ok = ok and row_ok
        rows.append(
            {
                "page": i,
                "width_pt": int(round(page.rect.width)),
                "height_pt": int(round(page.rect.height)),
                "images": len(page.get_images()),
                "text_blocks": len(blocks),
                "min_font_pt": round(min_font, 1),
                "font_sizes_pt": ";".join(str(x) for x in sizes),
                "max_text_bottom_pt": round(max_y, 1),
                "text_overlaps": overlaps,
                "off_page_blocks": off_page,
                "ink_ratio": round(ink_ratio, 4),
                "preview_png": str(png.relative_to(C.ROOT)),
                "ok": bool(row_ok),
            }
        )
    doc.close()
    import pandas as pd

    df = pd.DataFrame(rows)
    df.to_csv(AUDIT_CSV, index=False)
    print(f"[visual] pages={len(df)} ok={int(df.ok.sum())}/{len(df)} -> {AUDIT_CSV}")
    print(df[["page", "images", "text_blocks", "min_font_pt", "max_text_bottom_pt", "text_overlaps", "off_page_blocks", "ink_ratio", "ok"]].to_string(index=False))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(run(sys.argv[1] if len(sys.argv) > 1 else None))
