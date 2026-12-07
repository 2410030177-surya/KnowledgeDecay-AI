"""Validation and filename sanitization helpers for uploaded documents."""

import hashlib
import re
from dataclasses import dataclass
from datetime import date
from pathlib import PureWindowsPath


class DocumentValidationError(Exception):
    """Raised when an uploaded file or its metadata fails validation."""


ALLOWED_APPROVAL_STATUSES = (
    "Approved",
    "Draft",
    "Under Review",
    "Deprecated",
    "Archived",
)

ALLOWED_CATEGORIES = (
    "Policy",
    "SOP",
    "HR",
    "IT Security",
    "Finance",
    "Engineering",
    "Compliance",
    "Other",
)


@dataclass(frozen=True)
class DocumentMetadataInput:
    """User-supplied metadata for an uploaded document.

    Missing optional dates or supersession IDs remain None instead of being
    invented automatically.
    """

    title: str
    category: str
    version: str
    approval_status: str
    source_authority: str
    applicable_scope: str
    effective_start_date: str | None = None
    effective_end_date: str | None = None
    superseded_doc_id: str | None = None
    doc_id: str | None = None


def compute_sha256(file_bytes: bytes) -> str:
    """Return the lowercase SHA-256 hex digest of raw file bytes."""
    return hashlib.sha256(file_bytes).hexdigest()


def sanitize_filename(original_filename: str) -> str:
    """Convert any uploaded filename into a safe local filename without path traversal.

    Strips directory components (Windows or POSIX), removes unsafe characters,
    and preserves the lowercase extension if present.
    """
    # Normalize slashes and take only the final filename segment.
    cleaned = original_filename.replace("\x00", "").strip()
    base_name = PureWindowsPath(cleaned.replace("/", "\\")).name

    # Split stem and extension cleanly.
    if "." in base_name:
        stem, ext = base_name.rsplit(".", 1)
        safe_ext = "." + re.sub(r"[^a-zA-Z0-9]", "", ext).lower()
    else:
        stem, safe_ext = base_name, ""

    # Replace runs of disallowed characters with underscores.
    safe_stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", stem).strip("._-")
    if not safe_stem:
        safe_stem = "uploaded_document"

    # Keep filename length reasonable for Windows MAX_PATH limits.
    safe_stem = safe_stem[:80]
    return f"{safe_stem}{safe_ext}"


def validate_upload_file(
    original_filename: str,
    file_bytes: bytes,
    allowed_extensions: tuple[str, ...],
    max_upload_bytes: int,
) -> tuple[str, str]:
    """Validate uploaded filename, extension, non-empty payload, and size limit.

    Returns (safe_filename, file_type) where file_type is 'pdf' or 'txt'.
    """
    if not original_filename or not original_filename.strip():
        raise DocumentValidationError("Filename cannot be empty.")

    safe_name = sanitize_filename(original_filename)
    ext = "." + safe_name.rsplit(".", 1)[-1].lower() if "." in safe_name else ""
    if ext not in allowed_extensions:
        allowed_str = ", ".join(allowed_extensions)
        raise DocumentValidationError(
            f"Unsupported file type '{ext or 'none'}' for '{original_filename}'. "
            f"Allowed types: {allowed_str}."
        )

    if not file_bytes:
        raise DocumentValidationError(
            f"File '{original_filename}' is empty (0 bytes) and cannot be ingested."
        )

    if len(file_bytes) > max_upload_bytes:
        max_mb = max_upload_bytes / (1024 * 1024)
        raise DocumentValidationError(
            f"File '{original_filename}' exceeds the {max_mb:.0f} MB upload limit."
        )

    return safe_name, ext.lstrip(".")


def _parse_optional_iso_date(raw_date: str | None, field_name: str) -> str | None:
    """Parse an optional YYYY-MM-DD date string; return None if blank."""
    if raw_date is None:
        return None
    stripped = raw_date.strip()
    if not stripped:
        return None
    try:
        parsed = date.fromisoformat(stripped)
    except ValueError as exc:
        raise DocumentValidationError(
            f"Invalid {field_name} '{raw_date}'. Expected ISO format YYYY-MM-DD."
        ) from exc
    return parsed.isoformat()


def validate_metadata(
    metadata: DocumentMetadataInput,
    existing_doc_ids: set[str] | None = None,
) -> DocumentMetadataInput:
    """Validate required fields, effective date order, and supersession target.

    Does not invent missing optional dates or supersession IDs.
    """
    title = metadata.title.strip()
    category = metadata.category.strip()
    version = metadata.version.strip()
    approval_status = metadata.approval_status.strip()
    source_authority = metadata.source_authority.strip()
    applicable_scope = metadata.applicable_scope.strip()

    if not title:
        raise DocumentValidationError("Document title is required.")
    if not category:
        raise DocumentValidationError("Document category is required.")
    if not version:
        raise DocumentValidationError("Document version is required.")
    if approval_status not in ALLOWED_APPROVAL_STATUSES:
        raise DocumentValidationError(
            f"Invalid approval status '{approval_status}'. "
            f"Allowed: {', '.join(ALLOWED_APPROVAL_STATUSES)}."
        )
    if not source_authority:
        raise DocumentValidationError("Source authority is required.")
    if not applicable_scope:
        raise DocumentValidationError("Applicable scope is required.")

    start_date = _parse_optional_iso_date(
        metadata.effective_start_date, "effective_start_date"
    )
    end_date = _parse_optional_iso_date(
        metadata.effective_end_date, "effective_end_date"
    )
    if start_date and end_date and end_date < start_date:
        raise DocumentValidationError(
            f"Effective end date ({end_date}) cannot be earlier than start date ({start_date})."
        )

    doc_id = metadata.doc_id.strip() if metadata.doc_id else None
    superseded_id = (
        metadata.superseded_doc_id.strip() if metadata.superseded_doc_id else None
    )
    if superseded_id == "":
        superseded_id = None

    if superseded_id and doc_id and superseded_id == doc_id:
        raise DocumentValidationError("A document cannot supersede itself.")

    if superseded_id and existing_doc_ids is not None and superseded_id not in existing_doc_ids:
        raise DocumentValidationError(
            f"Superseded document ID '{superseded_id}' does not exist in the database."
        )

    return DocumentMetadataInput(
        title=title,
        category=category,
        version=version,
        approval_status=approval_status,
        source_authority=source_authority,
        applicable_scope=applicable_scope,
        effective_start_date=start_date,
        effective_end_date=end_date,
        superseded_doc_id=superseded_id,
        doc_id=doc_id,
    )
