# PDF and TIFF table converter

Convert scanned PDF pages or TIFF images into an Excel workbook, or convert a
TIFF (including multiple frames) to PDF. Each input page becomes a separate
worksheet. Cell contents are saved as text so identifiers and leading zeroes
are preserved.

## Installation

Requires Python 3.10 or later and [Tesseract OCR](https://github.com/tesseract-ocr/tesseract)
on your PATH for Excel conversion. Install the Tesseract language data for the
languages you need (English is the default). For example, on Ubuntu:

```sh
sudo apt-get install tesseract-ocr tesseract-ocr-eng
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```sh
python pdf_to_excel.py excel scan.pdf tables.xlsx
python pdf_to_excel.py excel scan.tiff tables.xlsx --language eng --dpi 300
python pdf_to_excel.py pdf scan.tiff scan.pdf
```

Excel conversion automatically tries four page orientations, enhances contrast,
and corrects small skew when long straight lines are available. If automatic
orientation is wrong, use `--rotation 0`, `90`, `180`, or `270` to specify the
counterclockwise correction. `--dpi` controls PDF rendering (not TIFF images).
Use `--language` with an installed Tesseract language code, such as `eng` or
`eng+fra`. TIFF-to-PDF preserves page order and uses the TIFF resolution when
available; otherwise it assumes 72 DPI.

Ruled tables are extracted cell by cell. For pages without a detected grid, the
converter estimates rows and columns from OCR word positions. Complex layouts,
merged cells, severe blur, handwriting, and very poor scans may not be
recognized correctly; review the resulting workbook. Pages with no recognized
text produce empty worksheets. This tool is intended for trusted local files.

Run the tests with `python -m unittest -v`; OCR integration tests require
Tesseract and the DejaVu Sans font.