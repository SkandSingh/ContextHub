"""Structured document extraction used by the ingestion pipeline."""

from __future__ import annotations

from dataclasses import dataclass

from bs4 import BeautifulSoup

from app.ingestion.loaders.html import parse_html
from app.ingestion.loaders.office import parse_office
from app.ingestion.loaders.pdf import parse_pdf
from app.ingestion.loaders.text import parse_text


@dataclass(frozen=True)
class ExtractedTable:
    """A searchable table represented as labelled rows."""

    text: str
    table_index: int
    row_count: int
    column_count: int
    page_number: int | None = None


@dataclass(frozen=True)
class ExtractedDocument:
    text: str
    tables: list[ExtractedTable]


def _normalise_cell(value: str | None) -> str:
    return " ".join((value or "").split())


def _table_to_text(rows: list[list[str]]) -> str:
    """Make a table understandable to both embeddings and the answer model."""
    non_empty_rows = [row for row in rows if any(cell for cell in row)]
    if not non_empty_rows:
        return ""

    header = non_empty_rows[0]
    body = non_empty_rows[1:] or non_empty_rows
    header_text = " | ".join(header)
    body_text = "\n".join(
        " | ".join(
            f"{header[index] if index < len(header) else f'column_{index + 1}'}: {cell}"
            for index, cell in enumerate(row)
        )
        for row in body
    )
    return f"Table columns: {header_text}\nRows:\n{body_text}".strip()


def _extract_html_tables(file_path: str) -> list[ExtractedTable]:
    with open(file_path, "r", encoding="utf-8", errors="ignore") as handle:
        soup = BeautifulSoup(handle.read(), "html.parser")

    tables: list[ExtractedTable] = []
    for table_index, table in enumerate(soup.find_all("table"), start=1):
        rows = [
            [_normalise_cell(cell.get_text(" ", strip=True)) for cell in row.find_all(["th", "td"])]
            for row in table.find_all("tr")
        ]
        rows = [row for row in rows if row]
        text = _table_to_text(rows)
        if text:
            tables.append(
                ExtractedTable(
                    text=text,
                    table_index=table_index,
                    row_count=max(len(rows) - 1, 0),
                    column_count=max((len(row) for row in rows), default=0),
                )
            )
    return tables


def _extract_pdf_tables(file_path: str) -> list[ExtractedTable]:
    """Extract machine-readable PDF tables when pdfplumber can identify them."""
    try:
        import pdfplumber
    except ImportError:
        return []

    tables: list[ExtractedTable] = []
    table_index = 0
    with pdfplumber.open(file_path) as pdf:
        for page_number, page in enumerate(pdf.pages, start=1):
            for raw_table in page.extract_tables():
                rows = [
                    [_normalise_cell(cell) for cell in row]
                    for row in raw_table
                    if row
                ]
                text = _table_to_text(rows)
                if not text:
                    continue
                table_index += 1
                tables.append(
                    ExtractedTable(
                        text=text,
                        table_index=table_index,
                        row_count=max(len(rows) - 1, 0),
                        column_count=max((len(row) for row in rows), default=0),
                        page_number=page_number,
                    )
                )
    return tables


def extract_document(file_path: str) -> ExtractedDocument:
    """Extract text and separately searchable tables from supported file types."""
    extension = file_path.lower().rsplit(".", 1)[-1]
    if extension == "pdf":
        return ExtractedDocument(parse_pdf(file_path), _extract_pdf_tables(file_path))
    if extension in {"html", "htm"}:
        return ExtractedDocument(parse_html(file_path), _extract_html_tables(file_path))
    if extension == "txt":
        return ExtractedDocument(parse_text(file_path), [])
    if extension in {"docx", "pptx"}:
        return ExtractedDocument(parse_office(file_path), [])
    raise ValueError(f"Unsupported file type: {extension}")
