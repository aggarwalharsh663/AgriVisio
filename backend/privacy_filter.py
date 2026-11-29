"""Privacy-Safe Log Filter and Sanitizer for AgriVisio.

Ensures no patient data, farmer personal data, credentials, tokens, passwords,
or sensitive PII (emails, phone numbers, SSNs, medical IDs) are ever written
to stdout, stderr, or application log files.
"""

from __future__ import annotations

import logging
import re
from typing import Any

# PII and Sensitive Data Redaction Patterns
PATIENT_ID_PATTERN = re.compile(r"\b(?:PAT|MRN|PID)[-_]?[0-9]{5,12}\b", re.IGNORECASE)
EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,7}\b")
PHONE_PATTERN = re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b")
SSN_PATTERN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
TOKEN_PATTERN = re.compile(r"(?:token|bearer|secret|password|passwd|api_key|authorization)[=:\s]+['\"]?([a-zA-Z0-9_\-\.]{16,})['\"]?", re.IGNORECASE)
BEARER_HEADER_PATTERN = re.compile(r"Bearer\s+([a-zA-Z0-9_\-\.]{16,})", re.IGNORECASE)


def sanitize_log_message(msg: str) -> str:
    """Sanitize sensitive patient, farmer, and authentication data from a string."""
    if not isinstance(msg, str):
        return msg

    # Redact tokens and credentials
    cleaned = TOKEN_PATTERN.sub(lambda m: m.group(0).replace(m.group(1), "[REDACTED_SECRET]"), msg)
    cleaned = BEARER_HEADER_PATTERN.sub("Bearer [REDACTED_TOKEN]", cleaned)

    # Redact patient / clinical identifiers
    cleaned = PATIENT_ID_PATTERN.sub("[REDACTED_PATIENT_ID]", cleaned)

    # Redact PII (Email, Phone, SSN)
    cleaned = EMAIL_PATTERN.sub("[REDACTED_EMAIL]", cleaned)
    cleaned = PHONE_PATTERN.sub("[REDACTED_PHONE]", cleaned)
    cleaned = SSN_PATTERN.sub("[REDACTED_SSN]", cleaned)

    return cleaned


class PrivacySafeLogFilter(logging.Filter):
    """Logging filter that strips patient data, PII, and credentials from log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = sanitize_log_message(record.msg)

        if record.args:
            if isinstance(record.args, dict):
                record.args = {k: sanitize_log_message(v) if isinstance(v, str) else v for k, v in record.args.items()}
            elif isinstance(record.args, tuple):
                record.args = tuple(sanitize_log_message(a) if isinstance(a, str) else a for a in record.args)
            elif isinstance(record.args, list):
                record.args = [sanitize_log_message(a) if isinstance(a, str) else a for a in record.args]

        return True


def install_privacy_safe_logging(logger: logging.Logger | None = None) -> None:
    """Attach the privacy-safe filter to the specified logger or root logger."""
    target_logger = logger or logging.getLogger("agrivisio")
    # Check if already installed
    for f in target_logger.filters:
        if isinstance(f, PrivacySafeLogFilter):
            return

    target_logger.addFilter(PrivacySafeLogFilter())
