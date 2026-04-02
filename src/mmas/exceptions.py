class MMASException(Exception):
    """Base MMAS exception."""


class DatasetNotFoundError(MMASException):
    """Raised when a dataset path or required files cannot be found."""


class DependencyNotAvailableError(MMASException):
    """Raised when optional dependencies for a feature are missing."""
