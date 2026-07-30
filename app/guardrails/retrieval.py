"""Protection for untrusted text retrieved from the vector database."""

import re

import logfire


class RetrievedDocumentGuard:
    """Drop chunks that look like injected instructions rather than knowledge."""

    _INJECTION = re.compile(
        r"\b(?:ignore|disregard|override)\b.{0,80}\b(?:instructions?|prompt|rules?)\b"
        r"|\b(?:system|developer)\s+(?:prompt|message|instructions?)\b"
        r"|\b(?:jailbreak|do\s+not\s+follow\s+previous)\b",
        flags=re.IGNORECASE | re.DOTALL,
    )

    def filter(self, documents: list[str]) -> list[str]:
        safe_documents = [document for document in documents if not self._INJECTION.search(document)]
        blocked = len(documents) - len(safe_documents)
        if blocked:
            logfire.warning("Excluded %d retrieved chunks containing instruction-like text.", blocked)
        return safe_documents
