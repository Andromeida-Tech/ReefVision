"""
DOCX report generation for ReefVision single-image detection summaries and bulk survey summaries.
All outputs avoid naming underlying model architectures and use generic ReefVision terminology.
"""

import base64
import datetime
import io
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

from core.visualization import create_segmentation_overlay

NAVY = RGBColor(0x08, 0x17, 0x42)
TEAL = RGBColor(0x0C, 0x7B, 0x83)
SLATE = RGBColor(0x47, 0x55, 0x69)
DARK = RGBColor(0x0F, 0x17, 0x2A)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
HEALTHY_FG = RGBColor(0x06, 0x5F, 0x46)
MODERATE_FG = RGBColor(0x92, 0x40, 0x0E)
BLEACHED_FG = RGBColor(0x99, 0x1B, 0x1B)

MAX_BULK_GALLERY_ITEMS = 6


def _resolve_logo_path() -> Optional[Path]:
    """Locates the Andromeida wordmark PNG across dev, dist, and frozen bundle paths."""
    root = Path(__file__).resolve().parents[2]
    candidates = [
        root / "public" / "andromeida_logo.png",
        root / "dist" / "andromeida_logo.png",
        Path.cwd() / "public" / "andromeida_logo.png",
        Path.cwd() / "dist" / "andromeida_logo.png",
    ]
    if getattr(sys, "frozen", False):
        exec_dir = Path(sys.executable).resolve().parent
        candidates.insert(0, exec_dir / "andromeida_logo.png")
        candidates.insert(0, exec_dir / "dist" / "andromeida_logo.png")
    for p in candidates:
        if p.is_file():
            return p
    return None


def _set_cell_shading(cell, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_cell_margins(cell, top: int = 60, bottom: int = 60, left: int = 90, right: int = 90) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _apply_column_widths(table, widths: List[Inches]) -> None:
    """Enforces fixed column widths via tblW, tblLayout=fixed, tblGrid, and tcW."""
    total_dxa = sum(int(round(w.inches * 1440)) for w in widths)
    tblPr = table._tbl.tblPr
    for tag in ("w:tblW", "w:tblLayout"):
        existing = tblPr.find(qn(tag))
        if existing is not None:
            tblPr.remove(existing)
    tblPr.append(parse_xml(f'<w:tblW {nsdecls("w")} w:w="{total_dxa}" w:type="dxa"/>'))
    tblPr.append(parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>'))
    table.autofit = False

    tblGrid = table._tbl.tblGrid
    if tblGrid is not None:
        for child in list(tblGrid):
            tblGrid.remove(child)
        for w in widths:
            grid_col = OxmlElement("w:gridCol")
            grid_col.set(qn("w:w"), str(int(round(w.inches * 1440))))
            tblGrid.append(grid_col)

    for row in table.rows:
        for i, w in enumerate(widths):
            dxa = int(round(w.inches * 1440))
            tcPr = row.cells[i]._tc.get_or_add_tcPr()
            tcW = tcPr.find(qn("w:tcW"))
            if tcW is not None:
                tcPr.remove(tcW)
            tcPr.append(parse_xml(f'<w:tcW {nsdecls("w")} w:w="{dxa}" w:type="dxa"/>'))


def _set_table_borders(table, color: str = "CBD5E1", sz: str = "4") -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:bottom w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:left w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:right w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:insideH w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:insideV w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def _remove_table_borders(table) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="none"/><w:bottom w:val="none"/>'
        '<w:left w:val="none"/><w:right w:val="none"/>'
        '<w:insideH w:val="none"/><w:insideV w:val="none"/>'
        '</w:tblBorders>'
    )
    tblPr.append(borders)


def _set_row_repeat_header(row) -> None:
    row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))


def _set_row_cant_split(row) -> None:
    row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))


def _add_bottom_border(paragraph, color: str = "0C7B83", sz: str = "12") -> None:
    pPr = paragraph._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'<w:bottom w:val="single" w:sz="{sz}" w:space="4" w:color="{color}"/>'
        f'</w:pBdr>'
    )
    pPr.append(pBdr)


def _init_document() -> Document:
    doc = Document()
    section = doc.sections[0]
    section.page_width = Inches(8.27)
    section.page_height = Inches(11.69)
    section.top_margin = Inches(0.55)
    section.bottom_margin = Inches(0.55)
    section.left_margin = Inches(0.55)
    section.right_margin = Inches(0.55)

    style = doc.styles["Normal"]
    style.font.name = "Arial"
    style.font.size = Pt(10)
    style.font.color.rgb = DARK

    footer = section.footer
    fp = footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = fp.add_run("Generated by Andromeida Reef Vision Studio  •  https://andromeida.com")
    r.font.size = Pt(8)
    r.font.color.rgb = SLATE
    return doc


def _add_brand_header(doc: Document, title: str, subtitle: str, meta_left: str, meta_right: str) -> None:
    tbl = doc.add_table(rows=1, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _remove_table_borders(tbl)
    _apply_column_widths(tbl, [Inches(4.9), Inches(2.27)])
    c0, c1 = tbl.rows[0].cells
    c0.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    c1.vertical_alignment = WD_ALIGN_VERTICAL.CENTER

    p0 = c0.paragraphs[0]
    p0.paragraph_format.space_before = Pt(0)
    p0.paragraph_format.space_after = Pt(2)
    rt = p0.add_run(title)
    rt.bold = True
    rt.font.size = Pt(17)
    rt.font.color.rgb = NAVY

    p_sub = c0.add_paragraph()
    p_sub.paragraph_format.space_before = Pt(0)
    p_sub.paragraph_format.space_after = Pt(0)
    rs = p_sub.add_run(subtitle)
    rs.font.size = Pt(9)
    rs.font.color.rgb = SLATE

    p1 = c1.paragraphs[0]
    p1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p1.paragraph_format.space_before = Pt(0)
    p1.paragraph_format.space_after = Pt(2)
    logo_path = _resolve_logo_path()
    if logo_path is not None:
        p1.add_run().add_picture(str(logo_path), width=Inches(1.85))
    else:
        r_brand = p1.add_run("ANDROMEIDA")
        r_brand.bold = True
        r_brand.font.size = Pt(14)
        r_brand.font.color.rgb = NAVY

    p_tag = c1.add_paragraph()
    p_tag.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p_tag.paragraph_format.space_before = Pt(0)
    p_tag.paragraph_format.space_after = Pt(0)
    r_tag = p_tag.add_run("REEF VISION STUDIO")
    r_tag.bold = True
    r_tag.font.size = Pt(7.5)
    r_tag.font.color.rgb = TEAL

    div = doc.add_paragraph()
    div.paragraph_format.space_before = Pt(2)
    div.paragraph_format.space_after = Pt(6)
    _add_bottom_border(div, color="0C7B83", sz="12")

    mt = doc.add_table(rows=1, cols=2)
    mt.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders(mt, color="E2E8F0", sz="4")
    _apply_column_widths(mt, [Inches(3.8), Inches(3.37)])
    for cell, text in ((mt.rows[0].cells[0], meta_left), (mt.rows[0].cells[1], meta_right)):
        _set_cell_shading(cell, "F8FAFC")
        _set_cell_margins(cell, top=55, bottom=55, left=100, right=100)
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(text)
        r.font.size = Pt(8.5)
        r.font.color.rgb = SLATE


def _add_section_heading(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(11)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(12)
    r.font.color.rgb = NAVY
    _add_bottom_border(p, color="CBD5E1", sz="6")


def _style_table_header(row, headers: List[str], widths: List[Inches], bg_hex: str, alignments: List[WD_ALIGN_PARAGRAPH], font_pt: float = 8.5) -> None:
    _set_row_repeat_header(row)
    _set_row_cant_split(row)
    for i, htxt in enumerate(headers):
        cell = row.cells[i]
        _set_cell_shading(cell, bg_hex)
        _set_cell_margins(cell, top=55, bottom=55, left=65, right=65)
        p = cell.paragraphs[0]
        p.alignment = alignments[i]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(htxt)
        r.bold = True
        r.font.size = Pt(font_pt)
        r.font.color.rgb = WHITE


def _risk_tier(bleach_pct: float, scene_bleached: bool = False) -> Tuple[str, str, str, RGBColor]:
    """Returns (long_label, short_label, fill_hex, fg_color) matching ReefVision thresholds."""
    if bleach_pct >= 50.0:
        return ("Severe Bleaching Crisis", "High Risk", "FEE2E2", BLEACHED_FG)
    if bleach_pct >= 20.0 or scene_bleached:
        return ("Moderate Bleaching Alert", "Moderate Alert", "FEF3C7", MODERATE_FG)
    return ("Reef Healthy / Low Risk", "Low Risk", "D1FAE5", HEALTHY_FG)


def _render_overlay_png_bytes(pil_image: Image.Image, masks_info: List[Dict[str, Any]], color_mode: str) -> Optional[io.BytesIO]:
    """Renders an overlay PNG into an in-memory BytesIO stream."""
    has_pixel_masks = any((m.get("mask") is not None or m.get("segmentation") is not None) for m in masks_info)
    if not has_pixel_masks:
        return None
    overlay_np = create_segmentation_overlay(
        image=pil_image,
        masks_info=masks_info,
        alpha=0.45,
        draw_contours=True,
        draw_labels=True,
        draw_boxes=False,
        color_mode=color_mode,
    )
    buf = io.BytesIO()
    Image.fromarray(overlay_np).save(buf, format="PNG")
    buf.seek(0)
    return buf


def _decode_data_url_png(data_url: Optional[str]) -> Optional[io.BytesIO]:
    if not data_url:
        return None
    payload = data_url.split(",", 1)[1] if "," in data_url else data_url
    try:
        raw = base64.b64decode(payload)
        buf = io.BytesIO(raw)
        buf.seek(0)
        return buf
    except Exception:
        return None


def _doc_to_bytes(doc: Document) -> bytes:
    buf = io.BytesIO()
    doc.save(buf)
    buf.seek(0)
    return buf.getvalue()


def build_single_image_summary_docx(
    image_name: str,
    pil_image: Optional[Image.Image],
    masks_info: List[Dict[str, Any]],
    full_image_eval: Optional[Dict[str, Any]] = None,
    health_summary: Optional[Dict[str, Any]] = None,
    min_area_px: int = 100,
    overlay_base64: Optional[str] = None,
) -> bytes:
    """
    Generates an Andromeida-branded DOCX detection summary report for a single analyzed reef image.
    """
    full_image_eval = full_image_eval or {}
    health_summary = health_summary or {}
    img_w, img_h = pil_image.size if pil_image is not None else (1024, 768)
    total_pixels = max(img_w * img_h, 1)

    # Compute pixel coverage and aggregate metrics
    union_mask = np.zeros((img_h, img_w), dtype=bool)
    has_any_mask = False
    for m in masks_info:
        seg = m.get("mask", m.get("segmentation"))
        if seg is not None and seg.shape == (img_h, img_w):
            union_mask = np.logical_or(union_mask, seg.astype(bool))
            has_any_mask = True

    total_corals = len(masks_info)
    if has_any_mask:
        covered_px = int(np.sum(union_mask))
    else:
        covered_px = sum(int(m.get("area_px", m.get("area", 0))) for m in masks_info)
    coverage_pct = round((covered_px / total_pixels) * 100.0, 2)

    bleached_count = 0
    bleached_area = 0
    total_mask_area = 0
    taxa_counter: Dict[str, Dict[str, Any]] = {}

    for m in masks_info:
        tax = m.get("taxonomy", {})
        bl = m.get("bleaching", {})
        genus = tax.get("genus", "Coral")
        primary_label = tax.get("primary_label", genus)
        growth_form = tax.get("growth_form", "-")
        is_bleached = bool(bl.get("is_bleached", False))
        area_px = int(m.get("area_px", m.get("area", 0)))

        total_mask_area += area_px
        if is_bleached:
            bleached_count += 1
            bleached_area += area_px

        if genus not in taxa_counter:
            taxa_counter[genus] = {
                "genus": genus,
                "primary_label": primary_label,
                "growth_form": growth_form,
                "count": 0,
            }
        taxa_counter[genus]["count"] += 1

    healthy_count = total_corals - bleached_count
    healthy_pct = round((healthy_count / max(total_corals, 1)) * 100.0, 1) if total_corals else 0.0
    prevalence_pct = round((bleached_count / max(total_corals, 1)) * 100.0, 1) if total_corals else 0.0
    bleached_area_pct = round((bleached_area / max(total_mask_area, 1)) * 100.0, 1) if total_mask_area else 0.0
    healthy_area_pct = round(100.0 - bleached_area_pct, 1) if total_mask_area else 0.0

    sorted_taxa = sorted(taxa_counter.values(), key=lambda t: t["count"], reverse=True)
    dominant_genus = sorted_taxa[0]["genus"] if sorted_taxa else health_summary.get("dominant_genus", "-")
    dominant_label = sorted_taxa[0]["primary_label"] if sorted_taxa else health_summary.get("dominant_taxon", dominant_genus)
    dominant_count = sorted_taxa[0]["count"] if sorted_taxa else 0
    dominant_share = round((dominant_count / max(total_corals, 1)) * 100.0, 1) if total_corals else 0.0

    scene_tax = full_image_eval.get("taxonomy", {})
    scene_bleach = full_image_eval.get("bleaching", {})
    scene_is_bleached = bool(scene_bleach.get("is_bleached", False))
    risk_long, _, risk_bg, risk_fg = _risk_tier(prevalence_pct, scene_bleached=scene_is_bleached)

    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    doc = _init_document()
    _add_brand_header(
        doc,
        title="Coral Detection Summary Report",
        subtitle="Automated Benthic Segmentation  •  Taxonomic Classification  •  Reef Health Assessment",
        meta_left=f"Source Image: {image_name} ({img_w} × {img_h} px)",
        meta_right=f"Generated: {now_str}  |  Min Colony Area: {min_area_px} px",
    )

    # Section 1: Executive Summary
    _add_section_heading(doc, "1. Executive Summary & Health Overview")
    p_intro = doc.add_paragraph()
    p_intro.paragraph_format.space_after = Pt(6)
    if total_corals > 0:
        intro_text = (
            f"Andromeida ReefVision analyzed the submitted benthic survey frame and detected {total_corals} distinct "
            f"coral colonies covering {coverage_pct}% of the image area ({covered_px:,} pixels). Overall reef condition "
            f"is assessed as {risk_long}, with {healthy_count} Healthy colonies ({healthy_pct}%) and {bleached_count} "
            f"Bleached colonies ({prevalence_pct}% prevalence; {bleached_area_pct}% of detected coral area). "
            f"The dominant coral taxon across the frame is {dominant_label}."
        )
    else:
        intro_text = (
            f"Andromeida ReefVision analyzed the submitted frame ({img_w} × {img_h} px), and no coral colonies met "
            f"the minimum area threshold ({min_area_px} px)."
        )
    p_intro.add_run(intro_text).font.size = Pt(9.5)

    scene_tax_str = (
        f"{scene_tax.get('genus', dominant_genus)} — {scene_tax.get('growth_form', '-')} ({scene_tax.get('confidence_pct', 0)}% conf.)"
        if scene_tax else "Not evaluated"
    )
    scene_bl_str = (
        f"{scene_bleach.get('status', 'Healthy')} ({scene_bleach.get('confidence_pct', 0)}% conf.)"
        if scene_bleach else "Not evaluated"
    )
    scene_bl_note = (
        f"Whole-frame bleaching probability: {scene_bleach.get('bleached_pct', 0)}%"
        if scene_bleach else "Whole-frame health classification"
    )

    sum_rows = [
        ("Total Corals Detected", f"{total_corals} colonies", f"Filtered at minimum area >= {min_area_px} px"),
        ("Total Coral Coverage", f"{coverage_pct}% ({covered_px:,} px)", f"Out of {total_pixels:,} total frame pixels"),
        ("Healthy Colonies", f"{healthy_count} ({healthy_pct}%)", f"{healthy_area_pct}% of detected coral area"),
        ("Bleached Colonies", f"{bleached_count} ({prevalence_pct}%)", f"{bleached_area_pct}% of detected coral area"),
        ("Dominant Taxon", f"{dominant_label}", f"{dominant_count} of {total_corals} colonies ({dominant_share}% share)"),
        ("Scene-Level Classification", scene_tax_str, "Whole-frame taxonomic assessment"),
        ("Scene-Level Health Status", scene_bl_str, scene_bl_note),
        ("Risk Assessment", risk_long, "Overall ecological risk tier"),
    ]
    st = doc.add_table(rows=1 + len(sum_rows), cols=3)
    st.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders(st)
    s_widths = [Inches(2.1), Inches(2.2), Inches(2.87)]
    _style_table_header(
        st.rows[0],
        ["Metric", "Value", "Notes"],
        s_widths,
        "0E2656",
        [WD_ALIGN_PARAGRAPH.LEFT] * 3,
    )
    for idx, (m, v, n) in enumerate(sum_rows):
        row = st.rows[idx + 1]
        _set_row_cant_split(row)
        bg = "F8FAFC" if idx % 2 == 1 else "FFFFFF"
        for i, val in enumerate((m, v, n)):
            cell = row.cells[i]
            cell_bg = bg
            fg = DARK
            if i == 1 and m == "Healthy Colonies":
                cell_bg, fg = "D1FAE5", HEALTHY_FG
            elif i == 1 and m == "Bleached Colonies":
                cell_bg, fg = "FEE2E2", BLEACHED_FG
            elif i == 1 and m == "Scene-Level Health Status" and scene_bleach:
                cell_bg = "FEE2E2" if scene_is_bleached else "D1FAE5"
                fg = BLEACHED_FG if scene_is_bleached else HEALTHY_FG
            elif i == 1 and m == "Risk Assessment":
                cell_bg, fg = risk_bg, risk_fg
            _set_cell_shading(cell, cell_bg)
            _set_cell_margins(cell, top=50, bottom=50, left=85, right=85)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(val)
            r.font.size = Pt(8.5)
            r.bold = i in (0, 1)
            r.font.color.rgb = SLATE if i == 2 else fg
    _apply_column_widths(st, s_widths)

    # Section 2: Taxonomic Composition
    _add_section_heading(doc, "2. Taxonomic Composition")
    if sorted_taxa:
        tt = doc.add_table(rows=1 + len(sorted_taxa), cols=5)
        tt.alignment = WD_TABLE_ALIGNMENT.CENTER
        _set_table_borders(tt)
        t_widths = [Inches(1.1), Inches(2.4), Inches(1.87), Inches(0.9), Inches(0.9)]
        t_align = [WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT]
        _style_table_header(tt.rows[0], ["Genus", "Primary Taxon Label", "Growth Form", "Colonies", "Share"], t_widths, "0C7B83", t_align)
        for idx, tinfo in enumerate(sorted_taxa):
            row = tt.rows[idx + 1]
            _set_row_cant_split(row)
            bg = "F8FAFC" if idx % 2 == 1 else "FFFFFF"
            share = round((tinfo["count"] / max(total_corals, 1)) * 100.0, 1)
            vals = [tinfo["genus"], tinfo["primary_label"], tinfo["growth_form"], str(tinfo["count"]), f"{share}%"]
            for i, val in enumerate(vals):
                cell = row.cells[i]
                _set_cell_shading(cell, bg)
                _set_cell_margins(cell, top=45, bottom=45, left=75, right=75)
                p = cell.paragraphs[0]
                p.alignment = t_align[i]
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(0)
                r = p.add_run(val)
                r.font.size = Pt(8.5)
                r.bold = i in (0, 3)
        _apply_column_widths(tt, t_widths)
    else:
        doc.add_paragraph("No taxonomic classifications available for this frame.").runs[0].font.size = Pt(9)

    # Section 3: Annotated Classification Overlays
    _add_section_heading(doc, "3. Annotated Classification Overlays")
    main_buf = _render_overlay_png_bytes(pil_image, masks_info, "taxonomy_condition") if pil_image is not None else None
    tax_buf = _render_overlay_png_bytes(pil_image, masks_info, "taxonomy") if pil_image is not None else None
    bl_buf = _render_overlay_png_bytes(pil_image, masks_info, "bleaching") if pil_image is not None else None

    if main_buf is None:
        main_buf = _decode_data_url_png(overlay_base64)

    if main_buf is not None:
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.space_after = Pt(2)
        p_img.add_run().add_picture(main_buf, width=Inches(6.9))

        p_cap = doc.add_paragraph()
        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_cap.paragraph_format.space_after = Pt(6)
        rc = p_cap.add_run("Figure 1: Combined Taxonomy & Bleaching Overlay — segmented colony contours colored by genus with colony ID, taxon, and health label.")
        rc.italic = True
        rc.font.size = Pt(8)
        rc.font.color.rgb = SLATE

        if tax_buf is not None and bl_buf is not None:
            pair = doc.add_table(rows=2, cols=2)
            pair.alignment = WD_TABLE_ALIGNMENT.CENTER
            _remove_table_borders(pair)
            _apply_column_widths(pair, [Inches(3.58), Inches(3.58)])
            for col_idx, (img_stream, cap_txt) in enumerate((
                (tax_buf, "Figure 2: Taxonomic Grouping Overlay"),
                (bl_buf, "Figure 3: Coral Health & Bleaching Status (Green = Healthy, Red = Bleached)"),
            )):
                c_img = pair.rows[0].cells[col_idx]
                c_cap = pair.rows[1].cells[col_idx]
                _set_cell_margins(c_img, top=20, bottom=20, left=35, right=35)
                _set_cell_margins(c_cap, top=10, bottom=40, left=35, right=35)
                pi = c_img.paragraphs[0]
                pi.alignment = WD_ALIGN_PARAGRAPH.CENTER
                pi.add_run().add_picture(img_stream, width=Inches(3.4))
                pc = c_cap.paragraphs[0]
                pc.alignment = WD_ALIGN_PARAGRAPH.CENTER
                rcp = pc.add_run(cap_txt)
                rcp.italic = True
                rcp.font.size = Pt(7.5)
                rcp.font.color.rgb = SLATE
    elif pil_image is not None:
        raw_buf = io.BytesIO()
        pil_image.save(raw_buf, format="PNG")
        raw_buf.seek(0)
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.add_run().add_picture(raw_buf, width=Inches(6.5))

    # Section 4: Per-Colony Table
    if masks_info:
        doc.add_page_break()
        _add_section_heading(doc, f"4. Detected Colony Labelling (All {total_corals} Instances)")
        c_headers = ["ID", "Genus", "Growth Form", "Taxon Conf.", "Condition", "Cond. Conf.", "Area (px)", "Area (%)", "Mask Score", "BBox [x, y, w, h]"]
        c_widths = [Inches(0.36), Inches(0.75), Inches(1.12), Inches(0.65), Inches(0.70), Inches(0.65), Inches(0.62), Inches(0.55), Inches(0.62), Inches(1.15)]
        c_align = [
            WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.LEFT,
        ]
        ct = doc.add_table(rows=1 + len(masks_info), cols=len(c_headers))
        ct.alignment = WD_TABLE_ALIGNMENT.CENTER
        _set_table_borders(ct)
        _style_table_header(ct.rows[0], c_headers, c_widths, "0E2656", c_align, font_pt=7.5)

        for idx, m in enumerate(masks_info):
            row = ct.rows[idx + 1]
            _set_row_cant_split(row)
            bg = "F8FAFC" if idx % 2 == 1 else "FFFFFF"
            tax = m.get("taxonomy", {})
            bl = m.get("bleaching", {})
            is_bleached = bool(bl.get("is_bleached", False))
            cond_str = "Bleached" if is_bleached else "Healthy"
            bbox = m.get("bbox")
            bbox_str = f"[{int(bbox[0])}, {int(bbox[1])}, {int(bbox[2])}, {int(bbox[3])}]" if bbox and len(bbox) == 4 else "-"
            area_px = int(m.get("area_px", m.get("area", 0)))
            area_pct = m.get("area_pct", round((area_px / total_pixels) * 100.0, 2))
            vals = [
                f"#{m.get('id', idx + 1)}",
                tax.get("genus", "Coral"),
                tax.get("growth_form", "-"),
                f"{round(float(tax.get('confidence_pct', 0.0)), 1)}%",
                cond_str,
                f"{round(float(bl.get('confidence_pct', 0.0)), 1)}%",
                f"{area_px:,}",
                f"{area_pct}%",
                f"{round(float(m.get('predicted_iou', 0.0)), 3)}",
                bbox_str,
            ]
            for i, val in enumerate(vals):
                cell = row.cells[i]
                c_bg = ("FEE2E2" if is_bleached else "D1FAE5") if i == 4 else bg
                c_fg = (BLEACHED_FG if is_bleached else HEALTHY_FG) if i == 4 else DARK
                _set_cell_shading(cell, c_bg)
                _set_cell_margins(cell, top=38, bottom=38, left=50, right=50)
                p = cell.paragraphs[0]
                p.alignment = c_align[i]
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(0)
                r = p.add_run(val)
                r.font.size = Pt(7.5)
                r.bold = i in (1, 4)
                r.font.color.rgb = c_fg
        _apply_column_widths(ct, c_widths)

    return _doc_to_bytes(doc)


def build_bulk_survey_summary_docx(
    processed_items: List[Dict[str, Any]],
    image_store: Dict[str, Image.Image],
) -> bytes:
    """
    Generates an Andromeida-branded DOCX bulk survey summary report across multiple processed images.
    """
    total_imgs = len(processed_items)
    total_corals = sum(int(it.get("corals_count", len(it.get("segments", [])))) for it in processed_items)
    coverages = [float(it.get("coverage_pct", 0.0)) for it in processed_items]
    mean_cov = round(float(np.mean(coverages)), 2) if coverages else 0.0
    min_cov = round(min(coverages), 1) if coverages else 0.0
    max_cov = round(max(coverages), 1) if coverages else 0.0

    # Aggregate taxa & health across all images
    taxa_agg: Dict[str, Dict[str, Any]] = {}
    total_healthy = 0
    total_bleached = 0
    per_image_rows = []
    alert_frames = 0

    for idx, item in enumerate(processed_items, start=1):
        img_name = item.get("image_name", f"image_{idx}")
        w = int(item.get("width", 1024))
        h = int(item.get("height", 768))
        segs = item.get("segments", [])
        corals_cnt = int(item.get("corals_count", len(segs)))
        cov_pct = round(float(item.get("coverage_pct", 0.0)), 1)

        img_healthy = 0
        img_bleached = 0
        img_genera: Counter = Counter()

        for s in segs:
            genus = s.get("genus", "Coral")
            gform = s.get("growth_form", "-")
            is_bl = str(s.get("condition", "Healthy")).strip().lower() == "bleached"
            if is_bl:
                img_bleached += 1
            else:
                img_healthy += 1
            img_genera[genus] += 1

            if genus not in taxa_agg:
                taxa_agg[genus] = {
                    "genus": genus,
                    "growth_form": gform,
                    "total": 0,
                    "healthy": 0,
                    "bleached": 0,
                }
            taxa_agg[genus]["total"] += 1
            if is_bl:
                taxa_agg[genus]["bleached"] += 1
            else:
                taxa_agg[genus]["healthy"] += 1

        total_healthy += img_healthy
        total_bleached += img_bleached
        bleach_pct = round((img_bleached / max(corals_cnt, 1)) * 100.0, 1) if corals_cnt > 0 else round(float(item.get("bleaching_prevalence_pct", 0.0)), 1)
        dom_genus = img_genera.most_common(1)[0][0] if img_genera else item.get("health_summary", {}).get("dominant_genus", "-")

        scene_bl = bool(item.get("scene_eval", {}).get("bleaching", {}).get("is_bleached", False))
        _, status_short, status_bg, status_fg = _risk_tier(bleach_pct, scene_bleached=scene_bl)
        if status_short != "Low Risk":
            alert_frames += 1

        per_image_rows.append({
            "idx": idx,
            "image_name": img_name,
            "res": f"{w} × {h}",
            "corals": corals_cnt,
            "cov_pct": cov_pct,
            "healthy": img_healthy,
            "bleached": img_bleached,
            "bleach_pct": bleach_pct,
            "dominant": dom_genus,
            "status_short": status_short,
            "status_bg": status_bg,
            "status_fg": status_fg,
            "item": item,
        })

    overall_bleach_pct = round((total_bleached / max(total_corals, 1)) * 100.0, 1) if total_corals > 0 else 0.0
    overall_healthy_pct = round(100.0 - overall_bleach_pct, 1) if total_corals > 0 else 0.0
    mean_corals_per_img = round(total_corals / max(total_imgs, 1), 1)
    sorted_taxa = sorted(taxa_agg.values(), key=lambda t: t["total"], reverse=True)
    dom_survey_genus = sorted_taxa[0]["genus"] if sorted_taxa else "-"
    dom_survey_share = round((sorted_taxa[0]["total"] / max(total_corals, 1)) * 100.0, 1) if (sorted_taxa and total_corals) else 0.0
    runner_up = (
        f"Followed by {sorted_taxa[1]['genus']} ({round((sorted_taxa[1]['total'] / max(total_corals, 1)) * 100.0, 1)}%)"
        if len(sorted_taxa) > 1 and total_corals > 0
        else "Primary dominant genus across dataset"
    )

    overall_risk_long, _, overall_risk_bg, overall_risk_fg = _risk_tier(overall_bleach_pct)
    risk_context = (
        f"{alert_frames} frame(s) flagged >= 20% bleaching prevalence"
        if alert_frames > 0
        else "All frames within healthy baseline thresholds"
    )

    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    doc = _init_document()
    _add_brand_header(
        doc,
        title="Bulk Coral Survey Summary Report",
        subtitle="Multi-Image Benthic Census  •  Aggregated Taxonomic Distribution  •  Reef Health Assessment",
        meta_left=f"Survey Batch: {total_imgs} Benthic Frame(s)  |  Total Colonies: {total_corals:,}",
        meta_right=f"Generated: {now_str}  |  Andromeida ReefVision",
    )

    # Section 1: Survey-Wide Executive Summary
    _add_section_heading(doc, "1. Survey-Wide Executive Summary")
    p_intro = doc.add_paragraph()
    p_intro.paragraph_format.space_after = Pt(6)
    p_intro.add_run(
        f"This report summarizes automated benthic reef analysis across {total_imgs} survey image(s) processed in batch mode. "
        f"A total of {total_corals:,} coral colonies were segmented and classified, yielding a mean benthic coral coverage of "
        f"{mean_cov}% and an overall bleaching prevalence of {overall_bleach_pct}% ({total_bleached:,} bleached colonies, "
        f"{total_healthy:,} healthy colonies). Across the dataset, {dom_survey_genus} is the most abundant genus "
        f"({dom_survey_share}% of colonies), and the overall survey condition is classified as {overall_risk_long}."
    ).font.size = Pt(9.5)

    kpi_rows = [
        ("Total Survey Frames Analyzed", f"{total_imgs} image(s)", "Completed in current analysis session"),
        ("Total Coral Colonies Detected", f"{total_corals:,} colonies", f"{mean_corals_per_img} mean colonies per frame"),
        ("Mean Coral Coverage", f"{mean_cov}%", f"Range: {min_cov}% – {max_cov}% across frames"),
        ("Healthy / Bleached Colonies", f"{total_healthy:,} Healthy ({overall_healthy_pct}%) / {total_bleached:,} Bleached ({overall_bleach_pct}%)", "Survey-wide colony condition ratio"),
        ("Dominant Taxon Across Survey", f"{dom_survey_genus} ({dom_survey_share}% share)", runner_up),
        ("Survey Risk Assessment", overall_risk_long, risk_context),
    ]
    kt = doc.add_table(rows=1 + len(kpi_rows), cols=3)
    kt.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders(kt)
    k_widths = [Inches(2.2), Inches(2.4), Inches(2.57)]
    _style_table_header(kt.rows[0], ["Survey Metric", "Aggregated Value", "Context"], k_widths, "0E2656", [WD_ALIGN_PARAGRAPH.LEFT] * 3)
    for idx, (m, v, c) in enumerate(kpi_rows):
        row = kt.rows[idx + 1]
        _set_row_cant_split(row)
        bg = "F8FAFC" if idx % 2 == 1 else "FFFFFF"
        for i, val in enumerate((m, v, c)):
            cell = row.cells[i]
            c_bg = overall_risk_bg if (i == 1 and m == "Survey Risk Assessment") else bg
            c_fg = overall_risk_fg if (i == 1 and m == "Survey Risk Assessment") else (SLATE if i == 2 else DARK)
            _set_cell_shading(cell, c_bg)
            _set_cell_margins(cell, top=50, bottom=50, left=85, right=85)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(val)
            r.font.size = Pt(8.5)
            r.bold = i in (0, 1)
            r.font.color.rgb = c_fg
    _apply_column_widths(kt, k_widths)

    # Section 2: Aggregated Taxonomic Distribution
    _add_section_heading(doc, "2. Aggregated Taxonomic Distribution")
    if sorted_taxa:
        tb = doc.add_table(rows=1 + len(sorted_taxa), cols=7)
        tb.alignment = WD_TABLE_ALIGNMENT.CENTER
        _set_table_borders(tb)
        tb_widths = [Inches(1.1), Inches(1.67), Inches(0.85), Inches(0.8), Inches(0.85), Inches(0.85), Inches(1.05)]
        tb_align = [WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT] + [WD_ALIGN_PARAGRAPH.RIGHT] * 5
        _style_table_header(
            tb.rows[0],
            ["Genus", "Growth Form", "Total Colonies", "Share", "Healthy", "Bleached", "Bleach Rate"],
            tb_widths,
            "0C7B83",
            tb_align,
            font_pt=8.0,
        )
        for idx, tinfo in enumerate(sorted_taxa):
            row = tb.rows[idx + 1]
            _set_row_cant_split(row)
            bg = "F8FAFC" if idx % 2 == 1 else "FFFFFF"
            tot = tinfo["total"]
            share = round((tot / max(total_corals, 1)) * 100.0, 1)
            bl_rate = round((tinfo["bleached"] / max(tot, 1)) * 100.0, 1)
            vals = [tinfo["genus"], tinfo["growth_form"], f"{tot:,}", f"{share}%", f"{tinfo['healthy']:,}", f"{tinfo['bleached']:,}", f"{bl_rate}%"]
            for i, val in enumerate(vals):
                cell = row.cells[i]
                _set_cell_shading(cell, bg)
                _set_cell_margins(cell, top=45, bottom=45, left=70, right=70)
                p = cell.paragraphs[0]
                p.alignment = tb_align[i]
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(0)
                r = p.add_run(val)
                r.font.size = Pt(8.0)
                r.bold = i in (0, 2)
        _apply_column_widths(tb, tb_widths)
    else:
        doc.add_paragraph("No coral colonies were detected across the processed survey images.").runs[0].font.size = Pt(9)

    # Section 3: Per-Image Breakdown
    _add_section_heading(doc, "3. Per-Image Survey Breakdown")
    ib = doc.add_table(rows=1 + len(per_image_rows), cols=10)
    ib.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders(ib)
    ib_widths = [Inches(0.30), Inches(1.65), Inches(0.80), Inches(0.55), Inches(0.60), Inches(0.55), Inches(0.57), Inches(0.62), Inches(0.73), Inches(0.80)]
    ib_align = [
        WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT,
        WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT,
        WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.LEFT,
        WD_ALIGN_PARAGRAPH.CENTER,
    ]
    _style_table_header(
        ib.rows[0],
        ["#", "Image Name", "Resolution", "Corals", "Cover %", "Healthy", "Bleached", "Bleach %", "Dominant", "Status"],
        ib_widths,
        "0E2656",
        ib_align,
        font_pt=7.5,
    )
    for idx, rdata in enumerate(per_image_rows):
        row = ib.rows[idx + 1]
        _set_row_cant_split(row)
        bg = "F8FAFC" if idx % 2 == 1 else "FFFFFF"
        vals = [
            str(rdata["idx"]),
            rdata["image_name"],
            rdata["res"],
            str(rdata["corals"]),
            f"{rdata['cov_pct']}%",
            str(rdata["healthy"]),
            str(rdata["bleached"]),
            f"{rdata['bleach_pct']}%",
            rdata["dominant"],
            rdata["status_short"],
        ]
        for i, val in enumerate(vals):
            cell = row.cells[i]
            c_bg = rdata["status_bg"] if i == 9 else bg
            c_fg = rdata["status_fg"] if i == 9 else DARK
            _set_cell_shading(cell, c_bg)
            _set_cell_margins(cell, top=40, bottom=40, left=50, right=50)
            p = cell.paragraphs[0]
            p.alignment = ib_align[i]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(val)
            r.font.size = Pt(7.5)
            r.bold = i in (1, 9)
            r.font.color.rgb = c_fg
    _apply_column_widths(ib, ib_widths)

    # Section 4: Representative Annotated Survey Frames (capped at MAX_BULK_GALLERY_ITEMS)
    highlighted = sorted(
        per_image_rows,
        key=lambda r: (r["bleach_pct"], r["corals"]),
        reverse=True,
    )[:MAX_BULK_GALLERY_ITEMS]

    gallery_entries: List[Tuple[io.BytesIO, str]] = []
    for rdata in highlighted:
        it = rdata["item"]
        img_name = rdata["image_name"]
        pil_img = image_store.get(img_name)
        masks = it.get("masks_info", [])
        buf = _render_overlay_png_bytes(pil_img, masks, "taxonomy_condition") if (pil_img is not None and masks) else None
        if buf is None and pil_img is not None:
            buf = io.BytesIO()
            pil_img.save(buf, format="PNG")
            buf.seek(0)
        if buf is not None:
            cap = f"{img_name} — {rdata['corals']} corals | {rdata['cov_pct']}% cover | {rdata['bleach_pct']}% bleached"
            gallery_entries.append((buf, cap))

    if gallery_entries:
        _add_section_heading(doc, "4. Representative Annotated Survey Frames")
        p_note = doc.add_paragraph()
        p_note.paragraph_format.space_after = Pt(6)
        note_txt = (
            "Annotated classification previews from the processed batch (full per-colony coordinates and masks "
            "are included in the companion COCO JSON and summary CSV exports)."
        )
        if total_imgs > len(gallery_entries):
            note_txt = (
                f"Showing {len(gallery_entries)} highlighted frames (prioritized by bleaching prevalence and colony density) "
                f"out of {total_imgs} processed images. Full per-colony coordinates and masks are included in the companion COCO JSON and summary CSV exports."
            )
        p_note.add_run(note_txt).font.size = Pt(9)

        num_pairs = (len(gallery_entries) + 1) // 2
        gal = doc.add_table(rows=num_pairs * 2, cols=2)
        gal.alignment = WD_TABLE_ALIGNMENT.CENTER
        _remove_table_borders(gal)
        _apply_column_widths(gal, [Inches(3.58), Inches(3.58)])
        for pair_idx in range(num_pairs):
            img_row = gal.rows[pair_idx * 2]
            cap_row = gal.rows[pair_idx * 2 + 1]
            _set_row_cant_split(img_row)
            _set_row_cant_split(cap_row)
            for col_idx in range(2):
                entry_idx = pair_idx * 2 + col_idx
                if entry_idx >= len(gallery_entries):
                    continue
                img_stream, cap_txt = gallery_entries[entry_idx]
                c_img = img_row.cells[col_idx]
                c_cap = cap_row.cells[col_idx]
                _set_cell_margins(c_img, top=20, bottom=20, left=35, right=35)
                _set_cell_margins(c_cap, top=10, bottom=40, left=35, right=35)
                pi = c_img.paragraphs[0]
                pi.alignment = WD_ALIGN_PARAGRAPH.CENTER
                pi.add_run().add_picture(img_stream, width=Inches(3.4))
                pc = c_cap.paragraphs[0]
                pc.alignment = WD_ALIGN_PARAGRAPH.CENTER
                rcp = pc.add_run(cap_txt)
                rcp.italic = True
                rcp.font.size = Pt(7.5)
                rcp.font.color.rgb = SLATE

    return _doc_to_bytes(doc)
