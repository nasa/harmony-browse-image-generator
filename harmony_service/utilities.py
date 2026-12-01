"""Module containing service utility functionality."""

import re
from mimetypes import guess_type as guess_mime_type
from os.path import splitext
from pathlib import Path
from urllib.parse import urlparse

import requests
from boto3.exceptions import S3UploadFailedError
from botocore.exceptions import ClientError
from botocore.exceptions import ConnectionError as BotoConnectionError
from botocore.exceptions import HTTPClientError as BotoHTTPClientError
from botocore.exceptions import IncompleteReadError as BotoIncompleteReadError
from harmony_service_lib.exceptions import ServerException
from s3transfer.exceptions import RetriesExceededError as S3RetriesExceededError

KNOWN_MIME_TYPES = {
    '.nc4': 'application/x-netcdf4',
    '.h5': 'application/x-hdf5',
    '.wld': 'text/plain',
    '.jgw': 'text/plain',
    '.pgw': 'text/plain',
}

# Exceptions caused by network or infrastructure problems, rather than the
# request itself, which may succeed if Harmony retries the work item.
TRANSIENT_EXCEPTIONS = (
    ServerException,  # Download failed after exhausting harmony-service-lib retries
    requests.exceptions.ConnectionError,
    requests.exceptions.Timeout,
    BotoConnectionError,
    BotoHTTPClientError,
    BotoIncompleteReadError,
    S3UploadFailedError,
    # S3 download failed after exhausting s3transfer retries. The underlying
    # error is stored as an attribute, not chained via ``__cause__``.
    S3RetriesExceededError,
    ConnectionError,
    TimeoutError,
)


def get_tiled_file_extension(file_name: Path) -> str:
    """Return the correct extension to add to a staged file.

    The extension captures the optional dimension identifier (``.zNN``, added
    when a raster with more than 4 bands is written as one image per band) and
    the optional tile locator (``.rNNcNN``), in the order they appear in the
    file name, e.g. ``.z03.r00c02.png.aux.xml``.

    """
    ext_pattern = r'(\.z\d+)?(\.r\d+c\d+)?\.(png|jpg|pgw|jgw|txt)(.aux.xml)?'
    match = re.search(ext_pattern, file_name.name)
    return match.group()


def get_asset_name(name: str, url: str) -> str:
    """Return the name of the asset.

    For high-dimensional and tiled assets, we need to create a unique name beyond
    just the moniker of data, metadata, or auxiliary in order to store each item in
    the asset dictionary. The dimension identifier (``zNN``) and the tile locator
    (``rNNcNN``) are appended when present, e.g. ``data_z03_r00c02``.

    """
    band_id = re.search(r'\.(z\d+)\.', url)
    if band_id is not None:
        name = f'{name}_{band_id.groups()[0]}'

    tile_id = re.search(r'\.(r\d+c\d+)\.', url)
    if tile_id is not None:
        name = f'{name}_{tile_id.groups()[0]}'

    return name


def asset_matches_variable(asset_href: str, variable_name: str) -> bool:
    """Return True if the asset file name ends with the variable name.

    Some collections store each variable of a granule in a separate GeoTIFF
    as assets in the STAC item. The variable name is at the end of each filename,
    e.g. ``ECOv003_L2T_LSTE_42783_027_22MBB_20260121T154648_03_LST.tif``
    contains the ``LST`` variable.

    """
    file_stem = Path(urlparse(asset_href).path).stem
    return file_stem == variable_name or file_stem.endswith(f'_{variable_name}')


def get_file_mime_type(file_name: Path | str) -> str | None:
    """This function tries to infer the MIME type of a file string. If the
    `mimetypes.guess_type` function cannot guess the MIME type of the
    granule, a dictionary of known file types is checked using the file
    extension. That dictionary only contains keys for MIME types that
    `mimetypes.guess_type` cannot resolve.

    """
    mime_type = guess_mime_type(file_name, False)

    if not mime_type or mime_type[0] is None:
        mime_type = (KNOWN_MIME_TYPES.get(splitext(file_name)[1]), None)

    return mime_type[0]


def is_transient_error(exception: BaseException) -> bool:
    """Return True if the exception may succeed if retried.

    The exception and each exception that explicitly caused it (via
    ``raise ... from ...``) are checked, as HyBIG wraps underlying errors,
    e.g. a failed palette request is re-raised as a ``HyBIGError``.

    An error is transient if it is a network or infrastructure failure, or an
    HTTP response indicating a server error or throttling.

    """
    current: BaseException | None = exception
    while current is not None:
        if isinstance(current, TRANSIENT_EXCEPTIONS) or is_retryable_http_status(
            get_http_status_code(current)
        ):
            return True
        current = current.__cause__

    return False


def get_http_status_code(exception: BaseException) -> int | None:
    """Return the HTTP status code of a failed request, if available."""
    if isinstance(exception, requests.exceptions.HTTPError):
        if exception.response is not None:
            return exception.response.status_code
    elif isinstance(exception, ClientError):
        return exception.response.get('ResponseMetadata', {}).get('HTTPStatusCode')

    return None


def is_retryable_http_status(status_code: int | None) -> bool:
    """Return True for HTTP server errors (5xx) and throttling (429)."""
    return status_code is not None and (status_code == 429 or status_code >= 500)
