"""Audio Type and Size Validation for AgriVisio Voice Notes and Commentary.

Ensures strict validation of audio files uploaded as batch voice notes,
preventing memory exhaustion, arbitrary file execution, and disguised payloads.
"""

from __future__ import annotations

import io
from typing import Tuple

# Audio Resource Limits
UPLOAD_MAX_AUDIO_BYTES = 5 * 1024 * 1024  # 5 MB maximum for voice notes
ALLOWED_AUDIO_FORMATS = frozenset({"WAV", "MP3", "OGG", "WEBM", "M4A"})


class AudioSecurityError(ValueError):
    """Base exception for audio security and validation failures."""
    pass


class OversizedAudioError(AudioSecurityError):
    """Raised when audio content length exceeds maximum allowed byte size."""
    pass


class UnsupportedAudioFormatError(AudioSecurityError):
    """Raised when the actual container or audio codec is not permitted."""
    pass


class CorruptAudioError(AudioSecurityError):
    """Raised when audio headers are truncated, malformed, or unidentifiable."""
    pass


def validate_audio_header(
    raw_bytes: bytes,
    max_bytes: int = UPLOAD_MAX_AUDIO_BYTES,
    allowed_formats: frozenset[str] = ALLOWED_AUDIO_FORMATS,
) -> Tuple[str, str]:
    """Validate audio bytes before saving or processing.

    Inspects container and codec magic numbers without spawning audio decoding subprocesses.
    Enforces maximum size (5 MB), allowable formats (WAV, MP3, OGG, WebM, M4A), and rejects
    corrupt, truncated, executable, or non-audio payloads.

    Returns:
        tuple of (format_name, mime_type)

    Raises:
        OversizedAudioError: If raw bytes exceed max_bytes.
        UnsupportedAudioFormatError: If container is not an allowed audio format.
        CorruptAudioError: If headers are truncated or malformed.
    """
    if len(raw_bytes) > max_bytes:
        raise OversizedAudioError(f"Audio file must be {max_bytes // (1024 * 1024)} MB or smaller.")

    if not raw_bytes or len(raw_bytes) < 12:
        raise CorruptAudioError("Audio file is empty or corrupted.")

    # 1. RIFF WAVE (.wav)
    if raw_bytes[:4] == b"RIFF" and len(raw_bytes) >= 12 and raw_bytes[8:12] == b"WAVE":
        if "WAV" not in allowed_formats:
            raise UnsupportedAudioFormatError("WAV audio format not allowed.")
        return "WAV", "audio/wav"

    # 2. Ogg container (.ogg, .oga, .opus)
    if raw_bytes[:4] == b"OggS":
        if "OGG" not in allowed_formats:
            raise UnsupportedAudioFormatError("OGG audio format not allowed.")
        return "OGG", "audio/ogg"

    # 3. WebM audio (EBML container)
    if raw_bytes[:4] == b"\x1a\x45\xdf\xa3":
        if "WEBM" not in allowed_formats:
            raise UnsupportedAudioFormatError("WebM audio format not allowed.")
        return "WEBM", "audio/webm"

    # 4. MP3 with ID3v2 tag (.mp3)
    if raw_bytes[:3] == b"ID3":
        if "MP3" not in allowed_formats:
            raise UnsupportedAudioFormatError("MP3 audio format not allowed.")
        return "MP3", "audio/mpeg"

    # 5. Raw MP3 sync frame (0xFF followed by 0xFB, 0xF3, 0xF2, 0xE0-0xFF)
    if raw_bytes[0] == 0xFF and (raw_bytes[1] & 0xE0) == 0xE0:
        if "MP3" not in allowed_formats:
            raise UnsupportedAudioFormatError("MP3 audio format not allowed.")
        return "MP3", "audio/mpeg"

    # 6. MP4/M4A audio container (ISO/IEC 14496-12)
    if len(raw_bytes) >= 12 and raw_bytes[4:8] == b"ftyp":
        major_brand = raw_bytes[8:12]
        if major_brand in (b"M4A ", b"isom", b"mp42", b"dash", b"aac "):
            if "M4A" not in allowed_formats:
                raise UnsupportedAudioFormatError("M4A audio format not allowed.")
            return "M4A", "audio/mp4"

    # Block common malicious disguised binaries
    if raw_bytes[:2] == b"MZ" or raw_bytes[:4] == b"\x7fELF":
        raise UnsupportedAudioFormatError("Executable binaries cannot be uploaded as audio.")
    if raw_bytes[:4] == b"%PDF":
        raise UnsupportedAudioFormatError("PDF documents cannot be uploaded as audio.")
    if raw_bytes[:4] == b"PK\x03\x04":
        raise UnsupportedAudioFormatError("Zip archives cannot be uploaded as audio.")

    raise UnsupportedAudioFormatError("Choose a valid WAV, MP3, OGG, WebM, or M4A audio file.")
