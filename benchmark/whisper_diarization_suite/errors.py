"""Suite error types used by the benchmark UI."""


class SuiteError(Exception):
    """User-facing suite / capture error (HTTP 400 in web UI)."""


class CaptureError(SuiteError):
    """Microphone could not be opened."""


class ModelNotReadyError(SuiteError):
    """Required models are missing from the distro folder."""
