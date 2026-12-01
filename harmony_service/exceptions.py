"""Module defining harmony service errors raised by HyBIG service."""

from harmony_service_lib.exceptions import NoRetryException
from harmony_service_lib.util import HarmonyException

SERVICE_NAME = 'harmony-browse-image-generator'


class HyBIGServiceError(HarmonyException):
    """Base service exception.

    Used for transient errors, e.g. network failures, that may succeed if
    Harmony retries the work item.

    """

    def __init__(self, message=None):
        """All service errors are assocated with SERVICE_NAME."""
        super().__init__(message=message, category=SERVICE_NAME)


class HyBIGNoRetryError(NoRetryException):
    """Service exception for errors that will not succeed if retried.

    Harmony will not retry a work item that fails with this exception.

    """


class HyBIGInvalidMessageError(HyBIGNoRetryError):
    """Input Harmony Message could not be used as presented."""
