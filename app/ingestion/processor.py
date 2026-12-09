import os
import sys
import shutil
import uuid
import json
from pathlib import Path
from typing import Any, Optional
import logfire

from app.config import settings
from app.logging_config import configure_logfire
from app.services.retrieval.embeddings import embed_texts, get_embedding_dim
from app.services.retrieval.pinecone_service import (
    clear_pinecone_index,
    get_index_stats,
    upsert_vectors,
)
from app.ingestion.chunking.splitter import chunk_text
from app.ingestion.structured import ExtractedTable, extract_document

configure_logfire(service_name="entrprise-ingestion-service")

PROCESSED_DATA_DIR = "processed_data"

def wipe_processed_output(source_type: Optional[str] = None):
    """Remove previously generated local processed-data output."""
    if source_type:
        target_dir = os.path.join(PROCESSED_DATA_DIR, source_type)
        if os.path.isdir(target_dir):
            shutil.rmtree(target_dir)
            logfire.info(f"Cleared local processed data at {target_dir}.")
        return

    if os.path.isdir(PROCESSED_DATA_DIR):
        shutil.rmtree(PROCESSED_DATA_DIR)
        logfire.info(f"Cleared local processed data at {PROCESSED_DATA_DIR}.")


def save_processed_locally(data: dict, source_type: str, filename: str) -> str:
    """Save parsed chunk metadata as JSON in processed_data/<source_type>/."""
    folder = os.path.join(PROCESSED_DATA_DIR, source_type)
    os.makedirs(folder, exist_ok=True)
    dest = os.path.join(folder, f"{filename}.json")
    with open(dest, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return dest


def _normalise_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """Keep Pinecone metadata limited to its supported JSON scalar/list values."""
    return {
        key: value
        for key, value in metadata.items()
        if value is not None and isinstance(value, (str, int, float, bool, list))
    }


def _build_chunk_records(
    text: str,
    tables: list[ExtractedTable],
    filename: str,
    source_type: str,
    document_metadata: dict[str, Any],
) -> list[dict[str, Any]]:
    common_metadata = _normalise_metadata(
        {
            "source": filename,
            "source_type": source_type,
            "topic": document_metadata.get("topic", "general"),
            "title": document_metadata.get("title", Path(filename).stem),
            "source_url": document_metadata.get("source_url"),
            "publisher": document_metadata.get("publisher"),
            "document_type": document_metadata.get("document_type"),
            "tags": document_metadata.get("tags", []),
        }
    )
    records: list[dict[str, Any]] = []
    for chunk_index, chunk in enumerate(chunk_text(text), start=1):
        records.append(
            {
                "text": chunk,
                "metadata": {
                    **common_metadata,
                    "content_type": "text",
                    "chunk_index": chunk_index,
                },
            }
        )

    for table in tables:
        for chunk_index, chunk in enumerate(chunk_text(table.text), start=1):
            records.append(
                {
                    "text": chunk,
                    "metadata": _normalise_metadata(
                        {
                            **common_metadata,
                            "content_type": "table",
                            "table_index": table.table_index,
                            "table_chunk_index": chunk_index,
                            "table_row_count": table.row_count,
                            "table_column_count": table.column_count,
                            "page_number": table.page_number,
                        }
                    ),
                }
            )
    return records


def process_file(
    file_path: str,
    filename: str,
    source_type: str,
    document_metadata: Optional[dict[str, Any]] = None,
):
    """Parse → chunk → save locally → embed → index in Pinecone."""
    with logfire.span("Processing File", file=filename, source=source_type):
        try:
            # 1. Extract text and any tables as independently searchable content.
            extracted = extract_document(file_path)
            full_text = extracted.text

            if not full_text or not full_text.strip():
                logfire.warning(f"No text extracted from {filename} — skipping.")
                return

            # 2. Create text/table chunks with source provenance and content metadata.
            records = _build_chunk_records(
                full_text,
                extracted.tables,
                filename,
                source_type,
                document_metadata or {},
            )
            if not records:
                return

            # 3. Save processed metadata locally
            processed_data = {
                "filename": filename,
                "source_type": source_type,
                "chunks": records,
            }
            local_path = save_processed_locally(processed_data, source_type, filename)
            logfire.info(f"Saved processed data → {local_path}")

            # 4. Embed and index in Pinecone
            with logfire.span("Vectorizing & Indexing"):
                embeddings = embed_texts([record["text"] for record in records])
                vectors = [
                    (
                        str(uuid.uuid4()),
                        vector,
                        {
                            "text": record["text"],
                            **record["metadata"],
                        },
                    )
                    for record, vector in zip(records, embeddings)
                ]
                upsert_vectors(vectors)
                logfire.info(f"Indexed {len(vectors)} vectors to Pinecone from {filename}.")

        except Exception as e:
            logfire.error(f"Failed to process {filename}: {e}")


def _load_source_manifest(dir_path: str) -> dict[str, dict[str, Any]]:
    manifest_path = Path(dir_path) / "sources.json"
    if not manifest_path.is_file():
        return {}
    with manifest_path.open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    return manifest.get("documents", {})


def process_directory(dir_path: str, source_type: str):
    """Process every file in a directory."""
    with logfire.span("Scanning Directory", path=dir_path, source=source_type):
        manifest = _load_source_manifest(dir_path)
        supported_extensions = {".pdf", ".html", ".htm", ".txt", ".docx", ".pptx"}
        files = [
            filename for filename in os.listdir(dir_path)
            if Path(filename).suffix.lower() in supported_extensions
            and os.path.isfile(os.path.join(dir_path, filename))
        ]
        logfire.info(f"Found {len(files)} files in {dir_path}.")
        for filename in files:
            process_file(
                os.path.join(dir_path, filename),
                filename,
                source_type,
                manifest.get(filename, {}),
            )


def run_universal_ingestion(base_dir: str, explicit_source_type: Optional[str] = None, wipe: bool = False):
    """
    Scan base_dir, map sub-folders to source types, and ingest all documents.
    Pass --wipe to clear the configured Pinecone index before ingestion.
    """
    with logfire.span("Universal Ingestion Started", base_directory=base_dir):
        expected_dimension = get_embedding_dim()
        stats = get_index_stats()
        if stats.dimension != expected_dimension:
            raise RuntimeError(
                "Pinecone index dimension does not match Gemini embeddings. "
                f"Expected {expected_dimension}, received {stats.dimension}."
            )

        if wipe:
            wipe_processed_output(explicit_source_type)
            with logfire.span("Clearing Pinecone Index"):
                clear_pinecone_index()
                logfire.info(
                    f"Cleared all vectors from Pinecone index "
                    f"'{settings.PINECONE_INDEX_NAME}'."
                )

        # Route to sub-folders or treat the whole dir as one source
        subdirs = [
            d for d in os.listdir(base_dir)
            if os.path.isdir(os.path.join(base_dir, d))
        ]

        if not subdirs:
            if explicit_source_type:
                source_type = explicit_source_type
            else:
                base_name = os.path.basename(os.path.normpath(base_dir)).lower()
                source_type = (
                    "true" if "true" in base_name
                    else "noisy" if "noisy" in base_name
                    else "general"
                )
            logfire.info(f"No sub-folders found — processing '{base_dir}' as '{source_type}'.")
            process_directory(base_dir, source_type)
        else:
            for subdir in subdirs:
                source_type = (
                    "true" if "true" in subdir.lower()
                    else "noisy" if "noisy" in subdir.lower()
                    else subdir
                )
                process_directory(os.path.join(base_dir, subdir), source_type)


if __name__ == "__main__":
    # Usage:
    #   python -m app.ingestion.processor DATA --wipe
    #   python -m app.ingestion.processor DATA/true_data true
    wipe_requested = "--wipe" in sys.argv
    clean_args = [a for a in sys.argv if a != "--wipe"]

    target_dir = clean_args[1] if len(clean_args) > 1 else "DATA"
    explicit_type = clean_args[2] if len(clean_args) > 2 else None

    if not os.path.exists(target_dir):
        print(f"Error: path '{target_dir}' does not exist.")
        sys.exit(1)

    run_universal_ingestion(target_dir, explicit_source_type=explicit_type, wipe=wipe_requested)
    logfire.info("Ingestion job completed.")
