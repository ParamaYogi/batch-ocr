#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Batch OCR automation for PDF folders.

Recursively finds PDFs, splits into page images, sends to OneOCR server,
and saves results as Markdown and CSV with embedded base64 images.

Usage:
    uv run batch-ocr <input_folder> [-o output_folder] [-s server_url] [--dpi 200]
"""

from __future__ import annotations

import argparse
import base64
import csv
import io
import os
import sys
import time
from pathlib import Path

import fitz  # PyMuPDF
import requests
from dotenv import load_dotenv

load_dotenv()

DEFAULT_SERVER = os.getenv("ONEOCR_URL", "")
DEFAULT_DPI = int(os.getenv("DPI", "200"))


# ---------------------------------------------------------------------------
# PDF -> page images
# ---------------------------------------------------------------------------

def pdf_to_page_images(pdf_path: Path, dpi: int = DEFAULT_DPI) -> list[bytes]:
    """Render each page of a PDF as a PNG byte string."""
    doc = fitz.open(str(pdf_path))
    images: list[bytes] = []
    zoom = dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)
    for page in doc:
        pix = page.get_pixmap(matrix=mat)
        images.append(pix.tobytes("png"))
    doc.close()
    return images


# ---------------------------------------------------------------------------
# Server communication
# ---------------------------------------------------------------------------

def check_server(server_url: str) -> bool:
    """Return True if the server is reachable and healthy."""
    try:
        resp = requests.get(f"{server_url}/", timeout=5)
        health = resp.json()
        if health.get("status") != "ok":
            print(f"Warning: server status is '{health.get('status')}' -- JAR may be missing")
        return True
    except requests.ConnectionError:
        return False


def ocr_page_image(server_url: str, image_bytes: bytes, filename: str) -> dict:
    """POST a single page image to /ocr/image and return the JSON response."""
    resp = requests.post(
        f"{server_url}/ocr/image",
        files={"file": (filename, io.BytesIO(image_bytes), "image/png")},
        timeout=300,
    )
    resp.raise_for_status()
    return resp.json()


# ---------------------------------------------------------------------------
# Process one PDF
# ---------------------------------------------------------------------------

def process_pdf(pdf_path: Path, server_url: str, dpi: int) -> list[dict]:
    """Split a PDF into pages, OCR each, return list of page result dicts."""
    print(f"  Rendering pages at {dpi} DPI...")
    page_images = pdf_to_page_images(pdf_path, dpi)
    print(f"  {len(page_images)} page(s)")

    results: list[dict] = []
    for i, img_bytes in enumerate(page_images, 1):
        print(f"  OCR page {i}/{len(page_images)}...", end=" ", flush=True)
        t0 = time.perf_counter()
        result = ocr_page_image(
            server_url, img_bytes, f"{pdf_path.stem}_page_{i:03d}.png"
        )
        elapsed = time.perf_counter() - t0

        result["page_number"] = i
        result["page_image_base64"] = base64.b64encode(img_bytes).decode("ascii")
        results.append(result)
        print(f"({elapsed:.1f}s)")

    return results


# ---------------------------------------------------------------------------
# Markdown output
# ---------------------------------------------------------------------------

def write_markdown(pdf_path: Path, pages: list[dict], output_path: Path) -> None:
    """Write OCR results as Markdown with inline base64 images."""
    lines: list[str] = []
    lines.append(f"# {pdf_path.name}\n")
    lines.append(f"Source: `{pdf_path}`  ")
    lines.append(f"Pages: {len(pages)}\n")
    lines.append("---\n")

    for page in pages:
        pn = page["page_number"]
        lines.append(f"## Page {pn}\n")

        # OCR text
        text = (page.get("text") or "").strip()
        if text:
            lines.append("### Text\n")
            lines.append(f"```\n{text}\n```\n")
        else:
            lines.append("*No text detected*\n")

        # Detected image regions
        images = page.get("images") or []
        if images:
            lines.append(f"### Detected Images ({len(images)})\n")
            for j, img in enumerate(images, 1):
                bbox = img.get("bbox", [0, 0, 0, 0])
                lines.append(f"#### Image {j}\n")
                lines.append(f"| Property | Value |")
                lines.append(f"|----------|-------|")
                lines.append(f"| Bounding box | x={bbox[0]}, y={bbox[1]}, w={bbox[2]}, h={bbox[3]} |")
                lines.append(f"| Variance | {img.get('variance', 'N/A')} |")
                lines.append(f"| Edge density | {img.get('edge_density', 'N/A')} |\n")

                b64 = img.get("base64", "")
                if b64:
                    lines.append(
                        f"![Image {j} from page {pn}](data:image/png;base64,{b64})\n"
                    )

        lines.append("---\n")

    output_path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# CSV output
# ---------------------------------------------------------------------------

CSV_FIELDS = [
    "pdf_file",
    "page_number",
    "type",
    "text",
    "bbox_x",
    "bbox_y",
    "bbox_w",
    "bbox_h",
    "variance",
    "edge_density",
    "image_base64",
]


def write_csv(pdf_path: Path, pages: list[dict], output_path: Path) -> None:
    """Write OCR results as a CSV -- one row per text block or image region."""
    with open(output_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()

        for page in pages:
            pn = page["page_number"]
            text = (page.get("text") or "").strip()

            # Text row for the whole page
            if text:
                writer.writerow({
                    "pdf_file": str(pdf_path),
                    "page_number": pn,
                    "type": "text",
                    "text": text,
                    "bbox_x": "",
                    "bbox_y": "",
                    "bbox_w": "",
                    "bbox_h": "",
                    "variance": "",
                    "edge_density": "",
                    "image_base64": "",
                })

            # One row per detected image region
            for img in page.get("images") or []:
                bbox = img.get("bbox", [0, 0, 0, 0])
                writer.writerow({
                    "pdf_file": str(pdf_path),
                    "page_number": pn,
                    "type": "image",
                    "text": "",
                    "bbox_x": bbox[0],
                    "bbox_y": bbox[1],
                    "bbox_w": bbox[2],
                    "bbox_h": bbox[3],
                    "variance": img.get("variance", ""),
                    "edge_density": img.get("edge_density", ""),
                    "image_base64": img.get("base64", ""),
                })


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Batch OCR: process a folder of PDFs through the OneOCR server"
    )
    parser.add_argument(
        "input_folder", help="Folder containing PDFs (searched recursively)"
    )
    parser.add_argument(
        "-o", "--output", default=None,
        help="Output folder (default: <input_folder>/ocr_output)",
    )
    parser.add_argument(
        "-s", "--server", default=DEFAULT_SERVER,
        help="OneOCR server URL (reads ONEOCR_URL from .env)",
    )
    parser.add_argument(
        "--dpi", type=int, default=DEFAULT_DPI,
        help=f"Render DPI for PDF pages (default: {DEFAULT_DPI})",
    )
    args = parser.parse_args()

    input_folder = Path(args.input_folder).resolve()
    if not input_folder.is_dir():
        print(f"Error: {input_folder} is not a directory")
        sys.exit(1)

    output_folder = (
        Path(args.output).resolve() if args.output else input_folder / "ocr_output"
    )
    output_folder.mkdir(parents=True, exist_ok=True)

    if not args.server:
        print("Error: ONEOCR_URL not set. Add it to .env or pass -s <url>")
        sys.exit(1)

    # Health check
    if not check_server(args.server):
        print(f"Error: cannot connect to OneOCR server at {args.server}")
        print("Start the server first or check ONEOCR_URL in .env")
        sys.exit(1)

    # Find PDFs
    pdfs = sorted(input_folder.rglob("*.pdf"))
    if not pdfs:
        print(f"No PDFs found in {input_folder}")
        sys.exit(0)

    print(f"Found {len(pdfs)} PDF(s) in {input_folder}")
    print(f"Output folder: {output_folder}")
    print(f"Server: {args.server}")
    print(f"DPI: {args.dpi}")
    print()

    total_pages = 0
    errors = 0
    t_start = time.perf_counter()

    for idx, pdf_path in enumerate(pdfs, 1):
        rel = pdf_path.relative_to(input_folder)
        print(f"[{idx}/{len(pdfs)}] {rel}")

        try:
            pages = process_pdf(pdf_path, args.server, args.dpi)
            total_pages += len(pages)

            # Preserve subfolder structure in output
            rel_stem = rel.with_suffix("")
            out_dir = output_folder / rel_stem.parent
            out_dir.mkdir(parents=True, exist_ok=True)

            md_path = out_dir / f"{rel_stem.name}.md"
            csv_path = out_dir / f"{rel_stem.name}.csv"

            write_markdown(pdf_path, pages, md_path)
            write_csv(pdf_path, pages, csv_path)

            print(f"  -> {md_path.relative_to(output_folder)}")
            print(f"  -> {csv_path.relative_to(output_folder)}")
        except Exception as e:
            print(f"  ERROR: {e}")
            errors += 1

        print()

    elapsed = time.perf_counter() - t_start
    print(f"Done: {len(pdfs)} PDF(s), {total_pages} page(s) in {elapsed:.1f}s")
    if errors:
        print(f"Errors: {errors}")
    print(f"Output: {output_folder}")


if __name__ == "__main__":
    main()
