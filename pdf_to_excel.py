"""Convert scanned PDF and TIFF tables to Excel, or TIFF pages to PDF."""

import argparse
import io
import math
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pymupdf
import pytesseract
from openpyxl import Workbook
from PIL import Image, ImageOps, ImageSequence
from pytesseract import Output


def image_pages(path, dpi):
    if path.suffix.lower() == ".pdf":
        with pymupdf.open(path) as document:
            for page in document:
                pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
                yield Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    else:
        with Image.open(path) as image:
            for frame in ImageSequence.Iterator(image):
                yield ImageOps.exif_transpose(frame).convert("RGB")


def prepare(image):
    gray = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY)
    if min(gray.shape) < 1200:
        gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15
    )


def remove_lines(image):
    horizontal, vertical = line_masks(image)
    lines = cv2.bitwise_or(horizontal, vertical)
    clean = image.copy()
    clean[cv2.dilate(lines, np.ones((3, 3), np.uint8)) > 0] = 255
    return clean, lines


def line_masks(image):
    inverted = 255 - image
    height, width = image.shape
    horizontal = cv2.morphologyEx(
        inverted, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, width // 12), 1))
    )
    vertical = cv2.morphologyEx(
        inverted, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(40, height // 12)))
    )
    return horizontal, vertical


def line_positions(mask, threshold, max_gap=6):
    indices = np.flatnonzero(mask >= threshold)
    if not len(indices):
        return []
    groups = [[int(indices[0])]]
    for index in indices[1:]:
        if index - groups[-1][-1] <= max_gap:
            groups[-1].append(int(index))
        else:
            groups.append([int(index)])
    return [int(round(float(np.mean(group)))) for group in groups]


def trim_table(table):
    if not table:
        return []
    rows = [list(row) for row in table]
    while rows and all(not value.strip() for value in rows[0]):
        rows.pop(0)
    while rows and all(not value.strip() for value in rows[-1]):
        rows.pop()
    if not rows:
        return []
    width = max(len(row) for row in rows)
    for row in rows:
        row.extend([""] * (width - len(row)))
    keep = [any(row[column].strip() for row in rows) for column in range(width)]
    return [[value for value, use in zip(row, keep) if use] for row in rows]


def table_quality(table):
    if not table:
        return -1.0
    rows = [list(row) for row in table if any(value.strip() for value in row)]
    if not rows:
        return -1.0
    width = max(len(row) for row in rows)
    for row in rows:
        row.extend([""] * (width - len(row)))
    non_empty = [value for row in rows for value in row if value.strip()]
    if not non_empty:
        return -1.0
    alnum = sum(any(char.isalnum() for char in value) for value in non_empty)
    density = len(non_empty) / (len(rows) * width)
    return alnum + density * 40 - width * 0.8 - len(rows) * 0.2


def ocr_cell(cell, language):
    if min(cell.shape) < 40:
        cell = cv2.resize(cell, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    psm = 7 if cell.shape[0] <= 90 else 6
    text = pytesseract.image_to_string(
        cell, lang=language, config=f"--oem 1 --psm {psm} -c preserve_interword_spaces=1"
    )
    return " ".join(text.split())


def deskew(image):
    height, width = image.shape
    lines = cv2.HoughLinesP(
        255 - image, 1, np.pi / 1800, threshold=max(40, min(width, height) // 6),
        minLineLength=max(40, min(width, height) // 4), maxLineGap=20
    )
    if lines is None:
        return image
    angles = []
    for x1, y1, x2, y2 in lines[:, 0]:
        angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
        angle = (angle + 45) % 90 - 45
        if abs(angle) <= 10:
            angles.append(angle)
    if not angles or abs(np.median(angles)) < 0.3:
        return image
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), float(np.median(angles)), 1)
    cosine, sine = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_width, new_height = int(height * sine + width * cosine), int(height * cosine + width * sine)
    matrix[0, 2] += (new_width - width) / 2
    matrix[1, 2] += (new_height - height) / 2
    return cv2.warpAffine(image, matrix, (new_width, new_height), borderValue=255)


def orient(image, language):
    clean, _ = remove_lines(image)
    best = image
    best_score = -1
    for turns in range(4):
        candidate = np.ascontiguousarray(np.rot90(clean, turns))
        data = pytesseract.image_to_data(
            candidate, lang=language, config="--psm 11", output_type=Output.DICT
        )
        confidences = [
            float(conf) for conf, text in zip(data["conf"], data["text"])
            if text.strip() and float(conf) >= 0
        ]
        score = sum(confidences)
        if score > best_score:
            best_score = score
            best = np.ascontiguousarray(np.rot90(image, turns))
    return best


def coordinates(values, tolerance):
    groups = []
    for value in sorted(values):
        if groups and value - np.mean(groups[-1]) <= tolerance:
            groups[-1].append(value)
        else:
            groups.append([value])
    return [float(np.mean(group)) for group in groups]


def ruled_table(image, language):
    clean, _ = remove_lines(image)
    horizontal, vertical = line_masks(image)
    horizontal_projection = np.count_nonzero(horizontal, axis=1)
    vertical_projection = np.count_nonzero(vertical, axis=0)
    rows = line_positions(horizontal_projection, max(20, image.shape[1] // 4))
    columns = line_positions(vertical_projection, max(20, image.shape[0] // 4))
    if len(rows) < 2 or len(columns) < 2:
        return []
    row_ranges = [(top, bottom) for top, bottom in zip(rows, rows[1:]) if bottom - top >= 12]
    column_ranges = [(left, right) for left, right in zip(columns, columns[1:]) if right - left >= 12]
    if not row_ranges or not column_ranges:
        return []
    table = []
    for top, bottom in row_ranges:
        row = []
        for left, right in column_ranges:
            x_pad = max(1, (right - left) // 25)
            y_pad = max(1, (bottom - top) // 25)
            y1, y2 = max(0, top + y_pad), min(clean.shape[0], bottom - y_pad)
            x1, x2 = max(0, left + x_pad), min(clean.shape[1], right - x_pad)
            if y2 <= y1 or x2 <= x1:
                row.append("")
                continue
            cell = clean[y1:y2, x1:x2]
            row.append(ocr_cell(cell, language))
        table.append(row)
    return trim_table(table)


def unruled_table(image, language):
    clean, _ = remove_lines(image)
    data = pytesseract.image_to_data(clean, lang=language, config="--psm 11", output_type=Output.DICT)
    words = []
    for i, text in enumerate(data["text"]):
        if text.strip() and float(data["conf"][i]) >= 0:
            x, y, w, h = (data[key][i] for key in ("left", "top", "width", "height"))
            words.append((x, y, w, h, text.strip()))
    if not words:
        return []
    height = float(np.median([word[3] for word in words]))
    row_positions = coordinates([y + h / 2 for x, y, w, h, text in words], max(5, height * 0.6))
    row_words = [[] for _ in row_positions]
    for word in words:
        row = min(range(len(row_positions)), key=lambda i: abs(row_positions[i] - word[1] - word[3] / 2))
        row_words[row].append(word)
    cells = []
    for row in row_words:
        chunks = []
        for x, y, w, h, text in sorted(row):
            if chunks and x - chunks[-1][1] <= height * 1.5:
                chunks[-1][1] = x + w
                chunks[-1][2].append(text)
            else:
                chunks.append([x, x + w, [text]])
        cells.append(chunks)
    columns = coordinates([chunk[0] for row in cells for chunk in row], max(10, height * 1.5))
    result = [["" for _ in columns] for _ in cells]
    for row, chunks in enumerate(cells):
        for x, end, text in chunks:
            col = min(range(len(columns)), key=lambda i: abs(columns[i] - x))
            result[row][col] = " ".join(filter(None, (result[row][col], " ".join(text))))
    return result


def to_excel(source, destination, dpi, language, rotation):
    workbook = Workbook()
    workbook.remove(workbook.active)
    for number, page in enumerate(image_pages(source, dpi), 1):
        image = deskew(prepare(page))
        if rotation == "auto":
            image = orient(image, language)
        else:
            image = np.ascontiguousarray(np.rot90(image, int(rotation) // 90))
        ruled = ruled_table(image, language)
        unruled = trim_table(unruled_table(image, language))
        table = ruled if table_quality(ruled) >= table_quality(unruled) else unruled
        sheet = workbook.create_sheet(f"Page {number}")
        for row in table:
            sheet.append([re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", value) for value in row])
            for cell in sheet[sheet.max_row]:
                if cell.data_type == "f":
                    cell.data_type = "s"
    if not workbook.sheetnames:
        raise ValueError("The input contains no pages.")
    workbook.save(destination)


def tiff_to_pdf(source, destination):
    with Image.open(source) as image, pymupdf.open() as document:
        for frame in ImageSequence.Iterator(image):
            dpi = frame.info.get("dpi", (72, 72))
            if not isinstance(dpi, (tuple, list)) or len(dpi) < 2:
                dpi = (72, 72)
            xdpi, ydpi = (float(value) if value and float(value) >= 10 else 72 for value in dpi[:2])
            page_image = ImageOps.exif_transpose(frame).convert("RGB")
            if page_image.size != frame.size:
                xdpi, ydpi = ydpi, xdpi
            width, height = page_image.size
            buffer = io.BytesIO()
            page_image.save(buffer, format="PNG")
            page = document.new_page(width=width * 72 / xdpi, height=height * 72 / ydpi)
            page.insert_image(page.rect, stream=buffer.getvalue())
        if not len(document):
            raise ValueError("The input contains no pages.")
        document.save(destination)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    excel = subparsers.add_parser("excel", help="Extract scanned tables to an XLSX workbook")
    excel.add_argument("input", type=Path)
    excel.add_argument("output", type=Path)
    excel.add_argument("--dpi", type=int, default=300, help="PDF rendering resolution (default: 300)")
    excel.add_argument("--language", default="eng", help="Installed Tesseract language code (default: eng)")
    excel.add_argument("--rotation", choices=("auto", "0", "90", "180", "270"), default="auto",
                       help="Counterclockwise correction in degrees, or auto (default)")
    pdf = subparsers.add_parser("pdf", help="Convert a TIFF to PDF")
    pdf.add_argument("input", type=Path)
    pdf.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    allowed = (".tif", ".tiff", ".pdf", ".jpg", ".jpeg", ".png") if args.command == "excel" else (".tif", ".tiff")
    expected = ".xlsx" if args.command == "excel" else ".pdf"
    if args.input.suffix.lower() not in allowed or args.output.suffix.lower() != expected:
        parser.error(f"Expected input {', '.join(allowed)} and output {expected}")
    if args.input.resolve() == args.output.resolve():
        parser.error("Input and output must be different files")
    if args.command == "excel" and args.dpi <= 0:
        parser.error("--dpi must be positive")
    try:
        if args.command == "excel":
            to_excel(args.input, args.output, args.dpi, args.language, args.rotation)
        else:
            tiff_to_pdf(args.input, args.output)
    except (OSError, ValueError, RuntimeError, pytesseract.TesseractError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
