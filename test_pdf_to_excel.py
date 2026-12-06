import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pymupdf
from openpyxl import load_workbook
from PIL import Image, ImageDraw, ImageFont

import pdf_to_excel


FONT = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")


def table_image():
    image = Image.new("RGB", (800, 480), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(str(FONT), 32)
    for x in (30, 270, 510, 770):
        draw.line((x, 30, x, 450), fill="black", width=3)
    for y in (30, 135, 240, 345, 450):
        draw.line((30, y, 770, y), fill="black", width=3)
    for r, row in enumerate((("Product", "Count", "Price"), ("Apples", "12", "25"),
                             ("Oranges", "31", "42"), ("Bananas", "16", "19"))):
        for c, value in enumerate(row):
            draw.text((45 + c * 240, 60 + r * 105), value, font=font, fill="black")
    return image


def broken_grid_table_image():
    image = Image.new("RGB", (820, 520), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(str(FONT), 30)
    for x in (30, 270, 510, 790):
        y = 30
        while y < 450:
            draw.line((x, y, x, min(y + 95, 450)), fill="black", width=3)
            y += 115
    for y in (30, 135, 240, 345, 450):
        x = 30
        while x < 790:
            draw.line((x, y, min(x + 120, 790), y), fill="black", width=3)
            x += 145
    for r, row in enumerate((("Product", "Count", "Price"), ("Apples", "12", "25"),
                             ("Oranges", "31", "42"), ("Bananas", "16", "19"))):
        for c, value in enumerate(row):
            draw.text((45 + c * 240, 58 + r * 105), value, font=font, fill="black")
    return image


class ConversionTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name)

    def test_multipage_tiff_to_pdf_preserves_order_and_size(self):
        source = self.path / "pages.tiff"
        Image.new("RGB", (200, 100), "red").save(
            source, save_all=True, append_images=[Image.new("RGB", (100, 200), "blue")],
            dpi=(100, 100)
        )
        destination = self.path / "pages.pdf"
        pdf_to_excel.tiff_to_pdf(source, destination)
        with pymupdf.open(destination) as document:
            self.assertEqual(len(document), 2)
            self.assertAlmostEqual(document[0].rect.width, 144, delta=0.1)
            self.assertAlmostEqual(document[1].rect.height, 144, delta=0.1)
            self.assertEqual(document[0].get_pixmap().pixel(20, 20), (255, 0, 0))
            self.assertEqual(document[1].get_pixmap().pixel(20, 20), (0, 0, 255))

    def test_missing_tiff_resolution_uses_default(self):
        source = self.path / "no-dpi.tif"
        Image.new("RGB", (200, 100), "white").save(source)
        destination = self.path / "pages.pdf"
        pdf_to_excel.tiff_to_pdf(source, destination)
        with pymupdf.open(destination) as document:
            self.assertAlmostEqual(document[0].rect.width, 200)

    def test_ocr_strings_are_not_excel_formulas(self):
        source = self.path / "input.tif"
        Image.new("RGB", (100, 100), "white").save(source)
        destination = self.path / "result.xlsx"
        with patch.object(pdf_to_excel, "ruled_table", return_value=[["=1+1"]]):
            pdf_to_excel.to_excel(source, destination, 300, "eng", "0")
        cell = load_workbook(destination).active["A1"]
        self.assertEqual(cell.value, "=1+1")
        self.assertEqual(cell.data_type, "s")

    @unittest.skipUnless(shutil.which("tesseract") and FONT.exists(), "Tesseract and DejaVu font required")
    def test_rotated_scanned_tiff_and_pdf(self):
        source = self.path / "table.tiff"
        table_image().rotate(90, expand=True).save(source)
        scanned_pdf = self.path / "scan.pdf"
        pdf_to_excel.tiff_to_pdf(source, scanned_pdf)
        for input_file in (source, scanned_pdf):
            with self.subTest(input=input_file.suffix):
                result = self.path / (input_file.suffix[1:] + ".xlsx")
                pdf_to_excel.to_excel(input_file, result, 150, "eng", "auto")
                rows = list(load_workbook(result).active.values)
                self.assertEqual(rows[0], ("Product", "Count", "Price"))
                self.assertEqual(rows[1], ("Apples", "12", "25"))
                self.assertEqual(rows[3], ("Bananas", "16", "19"))

    @unittest.skipUnless(shutil.which("tesseract") and FONT.exists(), "Tesseract and DejaVu font required")
    def test_skewed_low_contrast_table(self):
        image = table_image().rotate(4, expand=True, fillcolor="white")
        pixels = np.array(image)
        pixels = (pixels.astype(np.float32) * 0.45 + 140).clip(0, 255).astype(np.uint8)
        source = self.path / "faded.tiff"
        Image.fromarray(pixels).save(source)
        result = self.path / "faded.xlsx"
        pdf_to_excel.to_excel(source, result, 300, "eng", "0")
        rows = list(load_workbook(result).active.values)
        self.assertEqual(rows[0], ("Product", "Count", "Price"))
        self.assertEqual(rows[1], ("Apples", "12", "25"))

    @unittest.skipUnless(shutil.which("tesseract") and FONT.exists(), "Tesseract and DejaVu font required")
    def test_unruled_multipage_tiff(self):
        image = Image.new("RGB", (800, 480), "white")
        draw = ImageDraw.Draw(image)
        font = ImageFont.truetype(str(FONT), 32)
        for r, row in enumerate((("Product", "Count", "Price"), ("Apples", "12", "25"))):
            for c, value in enumerate(row):
                draw.text((40 + c * 245, 40 + r * 100), value, font=font, fill="black")
        source = self.path / "unruled.tif"
        image.save(source, save_all=True, append_images=[image])
        result = self.path / "unruled.xlsx"
        pdf_to_excel.to_excel(source, result, 300, "eng", "0")
        workbook = load_workbook(result)
        self.assertEqual(workbook.sheetnames, ["Page 1", "Page 2"])
        for sheet in workbook:
            self.assertEqual(list(sheet.values), [("Product", "Count", "Price"), ("Apples", "12", "25")])

    @unittest.skipUnless(shutil.which("tesseract") and FONT.exists(), "Tesseract and DejaVu font required")
    def test_broken_grid_scanned_table_uses_line_projection(self):
        source = self.path / "broken-grid.tiff"
        broken_grid_table_image().save(source)
        result = self.path / "broken-grid.xlsx"
        pdf_to_excel.to_excel(source, result, 300, "eng", "0")
        rows = list(load_workbook(result).active.values)
        self.assertEqual(rows[0], ("Product", "Count", "Price"))
        self.assertEqual(rows[1], ("Apples", "12", "25"))
        self.assertEqual(rows[3], ("Bananas", "16", "19"))

    def test_cli_rejects_bad_extensions_and_dpi(self):
        with self.assertRaises(SystemExit):
            pdf_to_excel.main(["pdf", "input.pdf", "output.pdf"])
        with self.assertRaises(SystemExit):
            pdf_to_excel.main(["excel", "input.tif", "output.xlsx", "--dpi", "0"])

    def test_cli_accepts_common_image_formats_for_excel(self):
        with patch.object(pdf_to_excel, "to_excel", return_value=None):
            self.assertEqual(pdf_to_excel.main(["excel", "input.jpg", "output.xlsx"]), 0)
            self.assertEqual(pdf_to_excel.main(["excel", "input.png", "output.xlsx"]), 0)


if __name__ == "__main__":
    unittest.main()
