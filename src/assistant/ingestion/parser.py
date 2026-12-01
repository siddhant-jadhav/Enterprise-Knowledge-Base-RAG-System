"""Document parsing and chunking utilities for PDF and Excel files."""

from pathlib import Path
import re

from langchain_text_splitters import RecursiveCharacterTextSplitter
from openpyxl import load_workbook
from pydantic import BaseModel, Field
from pypdf import PdfReader

from src.assistant.config import get_settings

SUPPORTED_EXTENSIONS = frozenset({".pdf", ".xlsx", ".xlsm"})


class DocumentChunk(BaseModel):
    """A single chunk extracted from a document with tenant/RBAC metadata."""

    doc_id: str
    chunk_id: str
    source_file: str
    page_number: int
    text: str
    tenant_id: str = "default"
    allowed_roles: list[str] = Field(default_factory=lambda: ["general"])


def _sanitize_doc_id(stem: str) -> str:
    """Convert a filename stem into a deterministic lowercase identifier."""
    sanitized = re.sub(r"[^a-zA-Z0-9_-]+", "_", stem).strip("_").lower()
    return sanitized or "document"


def _clean_whitespace(text: str) -> str:
    """Normalize line breaks and collapse excessive horizontal/vertical whitespace."""
    normalized = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t\u00a0]+", " ", line).strip() for line in normalized.split("\n")]
    joined = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", joined).strip()


def _create_splitter() -> RecursiveCharacterTextSplitter:
    """Build a text splitter configured from application settings."""
    settings = get_settings()
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
    )


def _build_chunks(
    text: str,
    *,
    splitter: RecursiveCharacterTextSplitter,
    doc_id: str,
    source_file: str,
    page_number: int,
    tenant_id: str,
    roles: list[str],
) -> list[DocumentChunk]:
    """Split cleaned text and construct deterministic DocumentChunk records."""
    return [
        DocumentChunk(
            doc_id=doc_id,
            chunk_id=f"{doc_id}_p{page_number}_c{idx}",
            source_file=source_file,
            page_number=page_number,
            text=chunk_text,
            tenant_id=tenant_id,
            allowed_roles=list(roles),
        )
        for idx, chunk_text in enumerate(splitter.split_text(text))
    ]


def parse_and_chunk_pdf(
    file_path: str | Path,
    tenant_id: str = "default",
    allowed_roles: list[str] | None = None,
) -> list[DocumentChunk]:
    """Extract, clean, and chunk a PDF page-by-page into DocumentChunk objects."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")

    splitter = _create_splitter()
    doc_id = _sanitize_doc_id(path.stem)
    roles = list(allowed_roles) if allowed_roles is not None else ["general"]
    reader = PdfReader(path)

    document_chunks: list[DocumentChunk] = []
    for page_number, page in enumerate(reader.pages, start=1):
        cleaned_text = _clean_whitespace(page.extract_text() or "")
        if not cleaned_text:
            continue
        document_chunks.extend(
            _build_chunks(
                cleaned_text,
                splitter=splitter,
                doc_id=doc_id,
                source_file=path.name,
                page_number=page_number,
                tenant_id=tenant_id,
                roles=roles,
            )
        )

    return document_chunks


def _format_cell(value: object) -> str:
    """Convert an Excel cell value into a cleaned string."""
    if value is None:
        return ""
    return _clean_whitespace(str(value))


def parse_and_chunk_excel(
    file_path: str | Path,
    tenant_id: str = "default",
    allowed_roles: list[str] | None = None,
) -> list[DocumentChunk]:
    """Extract, format row-by-row with headers, and chunk an Excel workbook."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Excel file not found: {path}")

    splitter = _create_splitter()
    doc_id = _sanitize_doc_id(path.stem)
    roles = list(allowed_roles) if allowed_roles is not None else ["general"]

    document_chunks: list[DocumentChunk] = []
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        for sheet_index, sheet_name in enumerate(workbook.sheetnames, start=1):
            worksheet = workbook[sheet_name]
            non_empty_rows: list[tuple[int, list[str]]] = []
            for row_number, raw_row in enumerate(worksheet.iter_rows(values_only=True), start=1):
                cells = [_format_cell(cell) for cell in raw_row]
                if any(cells):
                    non_empty_rows.append((row_number, cells))

            if not non_empty_rows:
                continue

            header_row_num, header_cells = non_empty_rows[0]
            headers = [
                cell if cell else f"Column_{col_idx + 1}"
                for col_idx, cell in enumerate(header_cells)
            ]

            formatted_lines: list[str] = []
            data_rows = non_empty_rows[1:]
            if not data_rows:
                pairs = [
                    f"{headers[i]}: {val}"
                    for i, val in enumerate(header_cells)
                    if val
                ]
                if pairs:
                    formatted_lines.append(
                        f"Sheet: {sheet_name} | Row {header_row_num} | " + " | ".join(pairs)
                    )
            else:
                for row_number, cells in data_rows:
                    pairs = [
                        f"{headers[i] if i < len(headers) else f'Column_{i + 1}'}: {val}"
                        for i, val in enumerate(cells)
                        if val
                    ]
                    if pairs:
                        formatted_lines.append(
                            f"Sheet: {sheet_name} | Row {row_number} | " + " | ".join(pairs)
                        )

            sheet_text = "\n".join(formatted_lines).strip()
            if not sheet_text:
                continue

            document_chunks.extend(
                _build_chunks(
                    sheet_text,
                    splitter=splitter,
                    doc_id=doc_id,
                    source_file=path.name,
                    page_number=sheet_index,
                    tenant_id=tenant_id,
                    roles=roles,
                )
            )
    finally:
        workbook.close()

    return document_chunks


def parse_and_chunk_file(
    file_path: str | Path,
    tenant_id: str = "default",
    allowed_roles: list[str] | None = None,
) -> list[DocumentChunk]:
    """Dispatch document parsing and chunking by file extension (.pdf, .xlsx, .xlsm)."""
    path = Path(file_path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return parse_and_chunk_pdf(path, tenant_id=tenant_id, allowed_roles=allowed_roles)
    if suffix in {".xlsx", ".xlsm"}:
        return parse_and_chunk_excel(path, tenant_id=tenant_id, allowed_roles=allowed_roles)
    raise ValueError(
        f"Unsupported file type '{path.suffix}'. Supported extensions: {sorted(SUPPORTED_EXTENSIONS)}"
    )
