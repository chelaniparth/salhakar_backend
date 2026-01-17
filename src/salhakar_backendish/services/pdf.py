"""PDF processing service - download and convert PDFs to HTML/Markdown."""

import base64
import os
import re
import tempfile
from pathlib import Path

import fitz  # PyMuPDF
import httpx

from ..core.config import settings

# Base URLs for PDF storage
BASE_URL = settings.s3_pdf_base_url
BASE_URL_SUPREME_COURT = settings.supreme_court_pdf_base_url


def get_pdf_url(row: dict) -> str | None:
    """Generate PDF URL from pdf_link in the database row."""
    if not row.get("pdf_link"):
        return None

    filename = os.path.basename(str(row["pdf_link"]).strip())
    if not filename.endswith(".pdf"):
        return None

    court_code = str(row.get("court_code", "")).replace("~", "_")
    return f"{BASE_URL}/year={row['year']}/court={court_code}/bench={row['bench']}/{filename}"


def get_pdf_supreme_court_url(year: int, path: str) -> str:
    """Generate Supreme Court PDF URL."""
    return f"{BASE_URL_SUPREME_COURT}/year={year}/english/{path}_EN.pdf"


def _clean_page_text(raw: str) -> str:
    """Clean up extracted page text."""
    lines = raw.splitlines()
    cleaned_lines = []

    for line in lines:
        s = line.strip()
        if not s:
            cleaned_lines.append("")
            continue
        # Skip common header/footer patterns
        if re.fullmatch(r"(?i)[A-Z]{1,3}\s*\d+\s*\d+\.odt", s):
            continue
        if re.fullmatch(r"\d{1,3}\s*/\s*\d{1,3}", s):
            continue
        if re.fullmatch(r"\d{4}:[A-Z\-:0-9]+", s):
            continue
        cleaned_lines.append(s)

    text = "\n".join(cleaned_lines)
    text = re.sub(r"Rs\.?\s*\n\s*([0-9])", r"Rs. \1", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def _table_to_markdown(table) -> str:
    """Convert PyMuPDF table to Markdown format."""
    try:
        rows = []
        for row in table.extract():
            if row:
                cells = [str(cell).strip().replace("|", "\\|") if cell else "" for cell in row]
                rows.append("| " + " | ".join(cells) + " |")

        if len(rows) < 2:
            return ""

        if rows:
            num_cols = len(rows[0].split("|")) - 2
            separator = "| " + " | ".join(["---"] * num_cols) + " |"
            return "\n".join([rows[0], separator] + rows[1:])
    except Exception:
        pass
    return ""


def _pdf_to_markdown(pdf_bytes: bytes, embed_images: bool = False) -> str:
    """Convert PDF to Markdown format with optional image embedding.
    
    Args:
        pdf_bytes: PDF file content as bytes
        embed_images: If True, extract and embed images as base64 data URIs
    """
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    md_parts = []

    for page_num in range(len(doc)):
        page = doc[page_num]
        blocks = page.get_text("dict")

        page_md = []
        current_paragraph = []
        prev_font_size = None

        # Extract images from the page if embedding is enabled
        embedded_images = []
        if embed_images:
            try:
                image_list = page.get_images()
                for img_index, img in enumerate(image_list):
                    try:
                        xref = img[0]
                        base_image = doc.extract_image(xref)
                        image_bytes = base_image["image"]
                        image_ext = base_image["ext"]
                        
                        # Convert to base64
                        b64_image = base64.b64encode(image_bytes).decode("ascii")
                        
                        # Determine MIME type
                        mime_types = {
                            "png": "image/png",
                            "jpg": "image/jpeg",
                            "jpeg": "image/jpeg",
                            "gif": "image/gif",
                            "bmp": "image/bmp",
                            "tiff": "image/tiff"
                        }
                        mime_type = mime_types.get(image_ext.lower(), "image/png")
                        
                        # Store image for embedding
                        embedded_images.append({
                            "index": img_index,
                            "data": b64_image,
                            "mime": mime_type,
                            "ext": image_ext
                        })
                    except Exception:
                        # Skip images that can't be extracted
                        continue
            except Exception:
                # If image extraction fails, continue without images
                pass

        for block in blocks.get("blocks", []):
            if "lines" not in block:
                continue

            for line in block["lines"]:
                line_text = []
                line_font_size = None

                for span in line.get("spans", []):
                    text = span.get("text", "").strip()
                    if not text:
                        continue

                    font_size = span.get("size", 0)
                    if line_font_size is None:
                        line_font_size = font_size

                    flags = span.get("flags", 0)
                    is_bold = flags & 16
                    is_italic = flags & 2

                    if is_bold and is_italic:
                        text = f"***{text}***"
                    elif is_bold:
                        text = f"**{text}**"
                    elif is_italic:
                        text = f"*{text}*"

                    line_text.append(text)

                if line_text:
                    line_str = " ".join(line_text)
                    is_header = False

                    if line_font_size and prev_font_size:
                        if line_font_size > prev_font_size * 1.3:
                            is_header = True

                    if not is_header and len(line_str) < 100:
                        if line_str.isupper() and len(line_str.split()) <= 10:
                            is_header = True

                    if is_header:
                        page_md.append(f"\n## {line_str}\n")
                        current_paragraph = []
                    else:
                        current_paragraph.append(line_str)

                    prev_font_size = line_font_size

            if current_paragraph:
                para_text = " ".join(current_paragraph)
                if para_text.strip():
                    para_text = _clean_page_text(para_text)
                    page_md.append(para_text + "\n\n")
                current_paragraph = []

        # Try to detect tables
        has_table = False
        try:
            find_tables = getattr(page, "find_tables", None)
            if callable(find_tables):
                tables = find_tables()
                table_list = getattr(tables, "tables", tables)
                if table_list and len(table_list) > 0:
                    has_table = True
                    for table in table_list:
                        md_table = _table_to_markdown(table)
                        if md_table:
                            page_md.append("\n" + md_table + "\n\n")
        except Exception:
            pass

        # If table detection failed, try checking drawings
        if not has_table:
            try:
                drawings = page.get_drawings()
                if drawings and len(drawings) >= 20:
                    has_table = True
            except Exception:
                pass

        # If page has complex tables, render entire page as image
        if has_table and embed_images:
            try:
                matrix = fitz.Matrix(2, 2)  # 2x zoom for better quality
                pix = page.get_pixmap(matrix=matrix, alpha=False)
                img_bytes = pix.tobytes("png")
                b64 = base64.b64encode(img_bytes).decode("ascii")
                page_md.append(f"\n\n![Table/Diagram from page {page_num + 1}](data:image/png;base64,{b64})\n\n")
            except Exception:
                # If image rendering fails, keep the text extraction
                pass

        # Embed extracted images from PDF (logos, diagrams, etc.)
        if embedded_images:
            for img in embedded_images:
                img_markdown = f"![Image {img['index'] + 1} from page {page_num + 1}](data:{img['mime']};base64,{img['data']})\n\n"
                page_md.append(img_markdown)

        if page_md:
            md_parts.append(f"\n\n---\n\n## Page {page_num + 1}\n\n" + "".join(page_md))

    doc.close()
    return "\n".join(md_parts)


def _build_html_document(html_content: str) -> str:
    """Wrap HTML content into a complete HTML document with styles."""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Judgement Document</title>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{
            font-family: 'Times New Roman', Georgia, serif;
            line-height: 1.35;
            background-color: rgb(245, 237, 227);
            color: #000;
            font-size: 17.6px;
        }}
        .judgments {{
            font-family: 'Times New Roman', Georgia, serif;
            font-size: 17.6px;
            background-color: #fff;
            padding: 10px;
            margin: 0;
        }}
        pre {{
            font-family: monospace;
            font-size: 13px;
            line-height: 18px;
            white-space: pre;
            margin: 0;
            padding: 0;
            background: transparent;
            border: none;
            overflow-x: auto;
        }}
        .table-image {{ max-width: 100%; height: auto; display: block; }}
        .page {{ margin: 18px auto; max-width: 860px; }}
    </style>
</head>
<body>
    <div class="judgments">
        {html_content}
    </div>
</body>
</html>"""


async def pdf_url_to_html_pymupdf(pdf_bytes: bytes) -> str:
    """Convert PDF to HTML using PyMuPDF."""
    pdf_document = fitz.open(stream=pdf_bytes, filetype="pdf")
    block_size = 3
    current_block = []
    pre_block_id = 1
    html_parts = []

    for page_index in range(len(pdf_document)):
        page = pdf_document[page_index]

        # Detect tables
        has_table = False
        try:
            find_tables = getattr(page, "find_tables", None)
            if callable(find_tables):
                tables = find_tables()
                table_list = getattr(tables, "tables", tables)
                if table_list and len(table_list) > 0:
                    has_table = True
        except Exception:
            pass

        if not has_table:
            try:
                drawings = page.get_drawings()
                if drawings and len(drawings) >= 20:
                    has_table = True
            except Exception:
                pass

        if has_table:
            if current_block:
                combined_text = "\n".join(current_block)
                combined_text = (
                    combined_text.replace("&", "&amp;")
                    .replace("<", "&lt;")
                    .replace(">", "&gt;")
                )
                html_parts.append(f'<pre id="pre_{pre_block_id}">{combined_text}</pre>')
                current_block = []
                pre_block_id += 1

            # Render table page as image
            try:
                matrix = fitz.Matrix(2, 2)
                pix = page.get_pixmap(matrix=matrix, alpha=False)
                img_bytes = pix.tobytes("png")
                b64 = base64.b64encode(img_bytes).decode("ascii")
                html_parts.append(
                    f'<div class="page-content table-page" data-page="{page_index+1}">'
                    f'<img class="table-image" alt="page {page_index+1}" '
                    f'src="data:image/png;base64,{b64}"></div>'
                )
                continue
            except Exception:
                page_html = page.get_text("html")
                html_parts.append(
                    f'<div class="page-content table-page" data-page="{page_index+1}">{page_html}</div>'
                )
                continue

        text_content = _clean_page_text(page.get_text("text"))
        current_block.append(text_content)

        if len(current_block) >= block_size or page_index == len(pdf_document) - 1:
            combined_text = "\n".join(current_block)
            combined_text = (
                combined_text.replace("&", "&amp;")
                .replace("<", "&lt;")
                .replace(">", "&gt;")
            )
            html_parts.append(f'<pre id="pre_{pre_block_id}">{combined_text}</pre>')
            current_block = []
            pre_block_id += 1

    pdf_document.close()
    return "\n".join(html_parts)


async def pdf_url_to_markdown(pdf_url: str, embed_images: bool = False) -> str:
    """Download PDF and convert to Markdown format with optional image embedding.
    
    Args:
        pdf_url: URL to the PDF file
        embed_images: If True, extract and embed images as base64 data URIs in markdown.
                     This makes the markdown self-contained - images are included inline.
    
    Returns:
        Markdown string with embedded images (as base64 data URIs if embed_images=True)
    """
    if not pdf_url:
        raise ValueError("PDF URL is required")

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.get(pdf_url)
            response.raise_for_status()
            pdf_bytes = response.content

        return _pdf_to_markdown(pdf_bytes, embed_images=embed_images)
    except Exception as e:
        raise RuntimeError(f"Failed to convert PDF to Markdown: {str(e)}")


async def pdf_url_to_html(pdf_url: str) -> str:
    """Download PDF and convert to HTML."""
    if not pdf_url:
        raise ValueError("PDF URL is required")

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.get(pdf_url)
            response.raise_for_status()
            pdf_bytes = response.content

        html_core = await pdf_url_to_html_pymupdf(pdf_bytes)
        return _build_html_document(html_core)

    except httpx.HTTPError as e:
        raise Exception(f"Failed to download PDF from {pdf_url}: {str(e)}")
    except Exception as e:
        raise Exception(f"Failed to convert PDF to HTML: {str(e)}")
