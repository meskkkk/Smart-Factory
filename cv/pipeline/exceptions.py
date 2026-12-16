class CameraError(Exception):
    """Base exception for camera-related errors."""


class CameraSourceNotFoundError(CameraError):
    """Raised when a video source does not exist."""


class CameraOpenError(CameraError):
    """Raised when a video source cannot be opened."""


class CameraNotOpenError(CameraError):
    """Raised when accessing a closed video source."""


class CameraReadError(CameraError):
    """Raised when a live video frame cannot be read."""