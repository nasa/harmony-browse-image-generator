from pathlib import Path
from unittest import TestCase

import requests
from boto3.exceptions import S3UploadFailedError
from botocore.exceptions import (
    ClientError,
    EndpointConnectionError,
    IncompleteReadError,
    ReadTimeoutError,
)
from harmony_service_lib.exceptions import ForbiddenException, ServerException
from s3transfer.exceptions import RetriesExceededError

from harmony_service.utilities import (
    asset_matches_variable,
    get_asset_name,
    get_file_mime_type,
    get_tiled_file_extension,
    is_transient_error,
)
from hybig.exceptions import HyBIGError


def http_error(status_code: int) -> requests.HTTPError:
    """Create a requests HTTPError for a response with the given status."""
    response = requests.Response()
    response.status_code = status_code
    return requests.HTTPError(response=response)


def client_error(status_code: int, code: str) -> ClientError:
    """Create a botocore ClientError with the given status and error code."""
    return ClientError(
        {
            'Error': {'Code': code, 'Message': 'message'},
            'ResponseMetadata': {'HTTPStatusCode': status_code},
        },
        'GetObject',
    )


def chained_error(cause: Exception) -> HyBIGError:
    """Return a HyBIGError explicitly raised from the given cause."""
    try:
        try:
            raise cause
        except Exception as exception:
            raise HyBIGError('wrapped') from exception
    except HyBIGError as hybig_error:
        return hybig_error


class TestUtilities(TestCase):
    """A class testing the hybig.utilities module."""

    def test_get_file_mime_type(self):
        """Ensure a MIME type can be retrieved from an input file path."""
        with self.subTest('File with MIME type known by Python.'):
            self.assertEqual(get_file_mime_type('file.nc'), 'application/x-netcdf')

        with self.subTest('File with MIME type retrieved from dictionary.'):
            self.assertEqual(get_file_mime_type('file.nc4'), 'application/x-netcdf4')

        with self.subTest('ESRI world file retrieves "text/plain"'):
            self.assertEqual(get_file_mime_type('file.wld'), 'text/plain')

        with self.subTest('File with entirely unknown MIME type.'):
            self.assertIsNone(get_file_mime_type('file.xyzzyx'))

    def test_get_tiled_file_extension(self):
        """Ensure correct extensions are extracted"""
        test_params = [
            (Path('/tmp/tmp4w/14316c44a.r00c02.png.aux.xml'), '.r00c02.png.aux.xml'),
            (Path('/tmp/tmp4w/14316c44a.png.aux.xml'), '.png.aux.xml'),
            (Path('/tmp/tmp4w/14316c44a.r00c02.png'), '.r00c02.png'),
            (Path('/tmp/tmp4w/14316c44a.png'), '.png'),
            (Path('/tmp/tmp4w/14316c44a.pgw'), '.pgw'),
            (Path('/tmp/tmp4w/14316c44a.r100c02.jpg.aux.xml'), '.r100c02.jpg.aux.xml'),
            (Path('/tmp/tmp4w/14316c44a.jpg.aux.xml'), '.jpg.aux.xml'),
            (Path('/tmp/tmp4w/14316c44a.r00c02.jpg'), '.r00c02.jpg'),
            (Path('/tmp/tmp4w/14316c44a.jpg'), '.jpg'),
            (Path('/tmp/tmp4w/14316c44a.jgw'), '.jgw'),
            # Per-dimension outputs (>4 band inputs) carry a .zNN identifier, which
            # may appear alone or alongside a tile locator.
            (Path('/tmp/tmp4w/14316c44a.z03.png'), '.z03.png'),
            (Path('/tmp/tmp4w/14316c44a.z03.pgw'), '.z03.pgw'),
            (Path('/tmp/tmp4w/14316c44a.z03.png.aux.xml'), '.z03.png.aux.xml'),
            (Path('/tmp/tmp4w/14316c44a.z03.r00c02.png'), '.z03.r00c02.png'),
            (
                Path('/tmp/tmp4w/14316c44a.z03.r00c02.png.aux.xml'),
                '.z03.r00c02.png.aux.xml',
            ),
        ]
        for test_path, expected_extension in test_params:
            actual_extension = get_tiled_file_extension(test_path)
            self.assertEqual(expected_extension, actual_extension)

    def test_get_asset_name(self):
        """Ensure correct asset names are generated"""
        test_params = [
            (
                ('name', 'https://tmp_bucket/tmp4w/14316c44a.r00c02.png.aux.xml'),
                'name_r00c02',
            ),
            (('name', 'https://tmp_bucket/tmp4w/14316c44a.png.aux.xml'), 'name'),
            (('name', 'https://tmp_bucket/tmp4w/14316c44a.r00c02.png'), 'name_r00c02'),
            (('name', 'https://tmp_bucket/tmp4w/14316c44a.png'), 'name'),
            (('name', 'https://tmp_bucket/tmp4w/14316c44a.pgw'), 'name'),
            (
                ('name', 'https://tmp_bucket/tmp4w/14316c44a.r100c02.jpg.aux.xml'),
                'name_r100c02',
            ),
            (('name', 'https://tmp_bucket/tmp4w/14316c44a.jpg.aux.xml'), 'name'),
            (
                ('name', 'https://tmp_bucket/tmp4w/14316c44a.r00c202.jpg'),
                'name_r00c202',
            ),
            (('name', 'https://tmp_bucket/tmp4w/14316c44a.jpg'), 'name'),
            (('name', 'https://tmp_bucket/tmp4w/14316c44a.jgw'), 'name'),
            # Per-dimension outputs get a dimension (z) identifier so each band's
            # assets remain distinct, optionally combined with a tile locator.
            (
                ('name', 'https://tmp_bucket/tmp4w/14316c44a.z03.png'),
                'name_z03',
            ),
            (
                ('name', 'https://tmp_bucket/tmp4w/14316c44a.z03.png.aux.xml'),
                'name_z03',
            ),
            (
                ('name', 'https://tmp_bucket/tmp4w/14316c44a.z03.r00c02.png'),
                'name_z03_r00c02',
            ),
        ]
        for test_params, expected_name in test_params:
            actual_name = get_asset_name(*list(test_params))
            self.assertEqual(expected_name, actual_name, f'params: {test_params}')

    def test_asset_matches_variable(self):
        """Ensure an asset is matched to a variable by the end of its file name."""
        granule_prefix = 'https://example.com/ECOv003_L2T_LSTE_42783_027_22MBB_03'
        test_params = [
            ((f'{granule_prefix}_LST.tif', 'LST'), True),
            ((f'{granule_prefix}_view_zenith.tif', 'view_zenith'), True),
            ((f'{granule_prefix}_view_zenith.tif', 'LST'), False),
            ((f'{granule_prefix}_LST_err.tif', 'LST'), False),
            ((f'{granule_prefix}_LST.tif', 'LST_err'), False),
            ((f'{granule_prefix}_QC.tif', 'qc'), False),
            ((f'{granule_prefix}_cloud.tif?token=abc_LST', 'LST'), False),
            (('s3://bucket/path/LST.tif', 'LST'), True),
            (('s3://bucket/path/granuleLST.tif', 'LST'), False),
            (('/local/path/granule_B01_WTR.tif', 'WTR'), True),
            (('/local/path/granule_B01_WTR.tif', 'B01_WTR'), True),
            (('/local/path/granule_B02_BWTR.tif', 'WTR'), False),
        ]
        for test_params, expected in test_params:
            actual = asset_matches_variable(*test_params)
            self.assertEqual(expected, actual, f'params: {test_params}')

    def test_is_transient_error(self):
        """Ensure network and infrastructure failures are retryable, while
        other failures are not.

        """
        transient_errors = [
            ('download retries exhausted', ServerException('server error')),
            ('requests connection error', requests.exceptions.ConnectionError()),
            ('requests timeout', requests.exceptions.ReadTimeout()),
            ('HTTP 500', http_error(500)),
            ('HTTP 503', http_error(503)),
            ('HTTP 429', http_error(429)),
            ('boto connection error', EndpointConnectionError(endpoint_url='url')),
            ('boto read timeout', ReadTimeoutError(endpoint_url='url')),
            ('S3 server error', client_error(503, 'SlowDown')),
            ('S3 upload failed', S3UploadFailedError('upload failed')),
            (
                'S3 download retries exhausted',
                RetriesExceededError(TimeoutError()),
            ),
            (
                'S3 incomplete read',
                IncompleteReadError(actual_bytes=1, expected_bytes=2),
            ),
            ('connection reset', ConnectionResetError()),
            ('socket timeout', TimeoutError()),
            ('wrapped connection error', chained_error(requests.ConnectionError())),
            ('wrapped HTTP 503', chained_error(http_error(503))),
            (
                'doubly wrapped HTTP 503',
                chained_error(chained_error(http_error(503))),
            ),
        ]
        for description, exception in transient_errors:
            with self.subTest(description):
                self.assertTrue(is_transient_error(exception))

        non_transient_errors = [
            ('forbidden download', ForbiddenException('forbidden')),
            ('HTTP 404', http_error(404)),
            ('HTTP error without response', requests.HTTPError()),
            ('S3 object missing', client_error(404, 'NoSuchKey')),
            ('S3 access denied', client_error(403, 'AccessDenied')),
            ('HyBIG library error', HyBIGError('bad input')),
            ('wrapped HTTP 404', chained_error(http_error(404))),
            ('wrapped value error', chained_error(ValueError('bad value'))),
            ('missing STAC asset', StopIteration()),
            ('memory error', MemoryError()),
        ]
        for description, exception in non_transient_errors:
            with self.subTest(description):
                self.assertFalse(is_transient_error(exception))
