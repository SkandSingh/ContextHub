from typing import List
import logfire

def _split_long_text(text: str, chunk_size: int) -> list[str]:
    """Split oversized paragraphs without cutting table rows or words abruptly."""
    parts: list[str] = []
    current = ""
    for token in text.split():
        if current and len(current) + len(token) + 1 > chunk_size:
            parts.append(current)
            current = token
        else:
            current = f"{current} {token}".strip()
    if current:
        parts.append(current)
    return parts


def chunk_text(text: str, chunk_size: int = 1500) -> List[str]:
    with logfire.span("-> Text Chunking",text_length=len(text)):
        if not text.strip():
            return[]
        
        paragraphs = text.split("\n\n")
        chunks = []
        current_chunk = ""

        for paragraph in paragraphs:
            parts = _split_long_text(paragraph, chunk_size) if len(paragraph) > chunk_size else [paragraph]
            for part in parts:
                if len(current_chunk) + len(part) < chunk_size:
                    current_chunk += part + "\n\n"
                else:
                    if current_chunk.strip():
                        chunks.append(current_chunk.strip())
                    current_chunk = part + "\n\n"
        
        if current_chunk.strip():
            chunks.append(current_chunk.strip())
            
        valid_chunks = [c for c in chunks if c.strip()]
        logfire.info(f"Generated {len(valid_chunks)} chunks")
        return valid_chunks
