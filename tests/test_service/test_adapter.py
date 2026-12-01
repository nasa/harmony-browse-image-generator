"""End-to-end tests of the Harmony Browse Image Generator (HyBIG)."""

from pathlib import Path
from shutil import copy, rmtree
from tempfile import mkdtemp
from unittest import TestCase
from unittest.mock import call, patch

import numpy as np
import rasterio
from boto3.exceptions import S3UploadFailedError
from harmony_service_lib.exceptions import (
    ForbiddenException,
    NoRetryException,
    ServerException,
)
from harmony_service_lib.message import Message
from harmony_service_lib.util import config
from pystac import Catalog
from rasterio.transform import array_bounds, from_bounds, from_origin
from rasterio.warp import Resampling

from harmony_service.adapter import BrowseImageGeneratorAdapter
from harmony_service.exceptions import (
    SERVICE_NAME,
    HyBIGNoRetryError,
    HyBIGServiceError,
)
from hybig.browse import (
    convert_multiband_to_raster,
    warp_thread_count,
)
from tests.utilities import Granule, create_stac


class TestAdapter(TestCase):
    """A class testing the harmony_service.adapter module."""

    @classmethod
    def setUpClass(cls):
        """Define test fixtures that can be shared between tests."""
        cls.access_token = 'fake-token'
        cls.granule_url = 'https://www.example.com/input.tiff'
        cls.input_stac = create_stac(Granule(cls.granule_url, 'image/tiff', ['data']))
        cls.staging_location = 's3://example-bucket'
        cls.fixtures = Path(__file__).resolve().parent.parent / 'fixtures'
        cls.red_tif_fixture = cls.fixtures / 'red.tif'
        cls.user = 'blightyear'

    def setUp(self):
        """Define test fixtures that are not shared between tests."""
        self.temp_dir = Path(mkdtemp())
        self.config = config(validate=False)

    def tearDown(self):
        if self.temp_dir.exists():
            rmtree(self.temp_dir)

    def assert_expected_output_catalog(
        self,
        catalog: Catalog,
        expected_browse_href: str,
        expected_browse_title: str,
        expected_browse_media_type: str,
        expected_world_href: str,
        expected_world_title: str,
        expected_world_media_type: str,
        expected_aux_href: str,
        expected_aux_title: str,
        expected_aux_media_type: str,
    ):
        """Check the contents of the Harmony output STAC. It should have a
        single data item. The URL, title and media type for this asset will
        be compared to supplied values.

        """
        items = list(catalog.get_items())
        self.assertEqual(len(items), 1)
        self.assertListEqual(
            list(items[0].assets.keys()), ['data', 'metadata', 'auxiliary']
        )
        self.assertDictEqual(
            items[0].assets['data'].to_dict(),
            {
                'href': expected_browse_href,
                'title': expected_browse_title,
                'type': expected_browse_media_type,
                'roles': ['data'],
            },
        )

        self.assertDictEqual(
            items[0].assets['metadata'].to_dict(),
            {
                'href': expected_world_href,
                'title': expected_world_title,
                'type': expected_world_media_type,
                'roles': ['metadata'],
            },
        )

        self.assertDictEqual(
            items[0].assets['auxiliary'].to_dict(),
            {
                'href': expected_aux_href,
                'title': expected_aux_title,
                'type': expected_aux_media_type,
                'roles': ['metadata'],
            },
        )

    @patch('harmony_service.adapter.TemporaryDirectory')
    @patch('hybig.browse.reproject')
    @patch('harmony_service.adapter.download')
    @patch('harmony_service.adapter.stage')
    def test_valid_request_jpeg(
        self, mock_stage, mock_download, mock_reproject, mock_temp_dir
    ):
        """Ensure a request with a correctly formatted message is fully
        processed.

        """
        mock_temp_dir.return_value.__enter__.return_value = self.temp_dir

        expected_downloaded_file = self.temp_dir / 'input.tiff'

        expected_browse_basename = 'input.jpg'
        expected_browse_full_path = self.temp_dir / 'input.jpg'

        expected_aux_basename = 'input.jpg.aux.xml'
        expected_aux_full_path = self.temp_dir / 'input.jpg.aux.xml'

        expected_world_basename = 'input.jgw'
        expected_world_full_path = self.temp_dir / 'input.jgw'

        expected_manifest_basename = 'input.txt'
        expected_manifest_full_path = self.temp_dir / 'manifest.txt'

        expected_browse_url = f'{self.staging_location}/{expected_browse_basename}'
        expected_world_url = f'{self.staging_location}/{expected_world_basename}'
        expected_aux_url = f'{self.staging_location}/{expected_aux_basename}'
        expected_manifest_url = f'{self.staging_location}/{expected_manifest_basename}'

        expected_browse_mime = 'image/jpeg'
        expected_world_mime = 'text/plain'
        expected_aux_mime = 'application/xml'
        expected_manifest_mime = 'text/plain'

        def move_tif(*args, **kwargs):
            """Copy fixture tiff to download location."""
            copy(self.red_tif_fixture, expected_downloaded_file)
            return expected_downloaded_file

        mock_download.side_effect = move_tif
        mock_stage.side_effect = [
            expected_browse_url,
            expected_aux_url,
            expected_world_url,
            expected_manifest_url,
        ]

        message = Message(
            {
                'accessToken': self.access_token,
                'callback': 'https://example.com/',
                'sources': [{'collection': 'C1234-EEDTEST', 'shortName': 'test'}],
                'stagingLocation': self.staging_location,
                'user': self.user,
                'format': {'mime': 'image/jpeg'},
            }
        )

        hybig = BrowseImageGeneratorAdapter(
            message, config=self.config, catalog=self.input_stac
        )

        _, output_catalog = hybig.invoke()

        # Ensure the output catalog contains the single, expected item:
        self.assert_expected_output_catalog(
            output_catalog,
            expected_browse_url,
            expected_browse_basename,
            expected_browse_mime,
            expected_world_url,
            expected_world_basename,
            expected_world_mime,
            expected_aux_url,
            expected_aux_basename,
            expected_aux_mime,
        )

        # Ensure a download was requested via harmony-service-lib:
        mock_download.assert_called_once_with(
            self.granule_url,
            self.temp_dir,
            logger=hybig.logger,
            cfg=hybig.config,
            access_token=self.access_token,
        )

        # Set up for testing reprojection validation calls.
        # All defaults will be computed
        # input CRS is preferred 4326,
        # Scale Extent from icd
        # dimensions from input data
        rio_data_array = rasterio.open(self.red_tif_fixture)
        left, bottom, right, top = array_bounds(
            rio_data_array.shape[0],
            rio_data_array.shape[1],
            rio_data_array.transform,
        )
        image_scale_extent = {'xmin': left, 'ymin': bottom, 'xmax': right, 'ymax': top}

        expected_width = round((right - left) / rio_data_array.transform.a)
        expected_height = round((top - bottom) / -rio_data_array.transform.e)
        expected_transform = from_bounds(
            image_scale_extent['xmin'],
            image_scale_extent['ymin'],
            image_scale_extent['xmax'],
            image_scale_extent['ymax'],
            expected_width,
            expected_height,
        )

        expected_params = {
            'width': expected_width,
            'height': expected_height,
            'crs': rio_data_array.crs,
            'transform': expected_transform,
            'driver': 'JPEG',
            'dtype': 'uint8',
            'dst_nodata': 255,
            'count': 3,
        }
        # JPEG output drops the alpha band and reprojects the 3 RGB bands in a
        # single call.
        raster = convert_multiband_to_raster(rio_data_array.read())
        expected_source = raster[0:3, :, :]

        # reproject is mocked, so the destination is left as the zeros
        # allocated by get_destination.
        expected_destination = np.zeros(
            (3, expected_params['height'], expected_params['width']), dtype='uint8'
        )

        self.assertEqual(mock_reproject.call_count, 1)
        actual_call = mock_reproject.call_args
        np.testing.assert_array_equal(
            actual_call.kwargs['source'], expected_source, strict=True
        )
        np.testing.assert_array_equal(
            actual_call.kwargs['destination'], expected_destination, strict=True
        )
        self.assertEqual(actual_call.kwargs['src_transform'], rio_data_array.transform)
        self.assertEqual(actual_call.kwargs['src_crs'], rio_data_array.crs)
        self.assertEqual(
            actual_call.kwargs['dst_transform'], expected_params['transform']
        )
        self.assertEqual(actual_call.kwargs['dst_crs'], expected_params['crs'])
        self.assertEqual(actual_call.kwargs['resampling'], Resampling.nearest)
        self.assertEqual(actual_call.kwargs['num_threads'], warp_thread_count())

        # Ensure the browse image and ESRI world file were staged as expected:
        mock_stage.assert_has_calls(
            [
                call(
                    expected_browse_full_path,
                    expected_browse_basename,
                    expected_browse_mime,
                    logger=hybig.logger,
                    location=self.staging_location,
                    cfg=self.config,
                ),
                call(
                    expected_aux_full_path,
                    expected_aux_basename,
                    expected_aux_mime,
                    logger=hybig.logger,
                    location=self.staging_location,
                    cfg=self.config,
                ),
                call(
                    expected_world_full_path,
                    expected_world_basename,
                    expected_world_mime,
                    logger=hybig.logger,
                    location=self.staging_location,
                    cfg=self.config,
                ),
                call(
                    expected_manifest_full_path,
                    expected_manifest_basename,
                    expected_manifest_mime,
                    logger=hybig.logger,
                    location=self.staging_location,
                    cfg=self.config,
                ),
            ]
        )

    @patch('harmony_service.adapter.TemporaryDirectory')
    @patch('hybig.browse.reproject')
    @patch('harmony_service.adapter.download')
    @patch('harmony_service.adapter.stage')
    def test_valid_request_png(
        self, mock_stage, mock_download, mock_reproject, mock_temp_dir
    ):
        """Ensure a request with a correctly formatted message is fully
        processed.

        """
        mock_temp_dir.return_value.__enter__.return_value = self.temp_dir

        expected_downloaded_file = self.temp_dir / 'input.tiff'

        expected_browse_basename = 'input.png'
        expected_browse_full_path = self.temp_dir / 'input.png'

        expected_aux_basename = 'input.png.aux.xml'
        expected_aux_full_path = self.temp_dir / 'input.png.aux.xml'

        expected_world_basename = 'input.pgw'
        expected_world_full_path = self.temp_dir / 'input.pgw'

        expected_manifest_basename = 'input.txt'
        expected_manifest_full_path = self.temp_dir / 'manifest.txt'

        expected_browse_url = f'{self.staging_location}/{expected_browse_basename}'
        expected_world_url = f'{self.staging_location}/{expected_world_basename}'
        expected_aux_url = f'{self.staging_location}/{expected_aux_basename}'
        expected_manifest_url = f'{self.staging_location}/{expected_manifest_basename}'

        expected_browse_mime = 'image/png'
        expected_world_mime = 'text/plain'
        expected_aux_mime = 'application/xml'
        expected_manifest_mime = 'text/plain'

        def move_tif(*args, **kwargs):
            """Copy fixture tiff to download location."""
            copy(self.red_tif_fixture, expected_downloaded_file)
            return expected_downloaded_file

        mock_download.side_effect = move_tif
        mock_stage.side_effect = [
            expected_browse_url,
            expected_aux_url,
            expected_world_url,
            expected_manifest_url,
        ]

        def fake_reproject(*args, **kwargs):
            """Simulate reproject landing data in the tile footprint.

            write_georaster_as_browse now skips tiles that are empty after
            reprojection, so the mocked reproject must fill the destination
            with a non-fill value or no output would be produced.
            """
            kwargs['destination'][...] = 1

        mock_reproject.side_effect = fake_reproject

        message = Message(
            {
                'accessToken': self.access_token,
                'callback': 'https://example.com/',
                'sources': [{'collection': 'C1234-EEDTEST', 'shortName': 'test'}],
                'stagingLocation': self.staging_location,
                'user': self.user,
                'format': {'mime': 'image/png'},
            }
        )

        hybig = BrowseImageGeneratorAdapter(
            message, config=self.config, catalog=self.input_stac
        )

        _, output_catalog = hybig.invoke()

        # Ensure the output catalog contains the single, expected item:
        self.assert_expected_output_catalog(
            output_catalog,
            expected_browse_url,
            expected_browse_basename,
            expected_browse_mime,
            expected_world_url,
            expected_world_basename,
            expected_world_mime,
            expected_aux_url,
            expected_aux_basename,
            expected_aux_mime,
        )

        # Ensure a download was requested via harmony-service-lib:
        mock_download.assert_called_once_with(
            self.granule_url,
            self.temp_dir,
            logger=hybig.logger,
            cfg=hybig.config,
            access_token=self.access_token,
        )

        # Set up for testing reprojection validation calls.
        # All defaults will be computed
        # input CRS is preferred 4326,
        # Scale Extent from icd
        # dimensions from input data
        rio_data_array = rasterio.open(self.red_tif_fixture)
        left, bottom, right, top = array_bounds(
            rio_data_array.shape[0],
            rio_data_array.shape[1],
            rio_data_array.transform,
        )
        image_scale_extent = {'xmin': left, 'ymin': bottom, 'xmax': right, 'ymax': top}

        expected_width = round((right - left) / rio_data_array.transform.a)
        expected_height = round((top - bottom) / -rio_data_array.transform.e)
        expected_transform = from_bounds(
            image_scale_extent['xmin'],
            image_scale_extent['ymin'],
            image_scale_extent['xmax'],
            image_scale_extent['ymax'],
            expected_width,
            expected_height,
        )

        expected_params = {
            'width': expected_width,
            'height': expected_height,
            'crs': rio_data_array.crs,
            'transform': expected_transform,
            'driver': 'PNG',
            'dtype': 'uint8',
            'dst_nodata': 0,
            'count': 3,
        }
        # PNG output reprojects the 4-band RGBA raster in a single call.
        expected_source = convert_multiband_to_raster(rio_data_array.read())

        # fake_reproject fills the destination with 1, and call_args holds a
        # live reference to that destination array, so the expected destination
        # matches the filled value rather than the initial zeros.
        expected_destination = np.full(
            (4, expected_params['height'], expected_params['width']),
            dtype='uint8',
            fill_value=1,
        )

        self.assertEqual(mock_reproject.call_count, 1)
        actual_call = mock_reproject.call_args
        np.testing.assert_array_equal(
            actual_call.kwargs['source'], expected_source, strict=True
        )
        np.testing.assert_array_equal(
            actual_call.kwargs['destination'], expected_destination, strict=True
        )
        self.assertEqual(actual_call.kwargs['src_transform'], rio_data_array.transform)
        self.assertEqual(actual_call.kwargs['src_crs'], rio_data_array.crs)
        self.assertEqual(
            actual_call.kwargs['dst_transform'], expected_params['transform']
        )
        self.assertEqual(actual_call.kwargs['dst_crs'], expected_params['crs'])
        self.assertEqual(
            actual_call.kwargs['dst_nodata'], expected_params['dst_nodata']
        )
        self.assertEqual(actual_call.kwargs['resampling'], Resampling.nearest)
        self.assertEqual(actual_call.kwargs['num_threads'], warp_thread_count())

        # Ensure the browse image and ESRI world file were staged as expected:
        mock_stage.assert_has_calls(
            [
                call(
                    expected_browse_full_path,
                    expected_browse_basename,
                    expected_browse_mime,
                    logger=hybig.logger,
                    location=self.staging_location,
                    cfg=self.config,
                ),
                call(
                    expected_aux_full_path,
                    expected_aux_basename,
                    expected_aux_mime,
                    logger=hybig.logger,
                    location=self.staging_location,
                    cfg=self.config,
                ),
                call(
                    expected_world_full_path,
                    expected_world_basename,
                    expected_world_mime,
                    logger=hybig.logger,
                    location=self.staging_location,
                    cfg=self.config,
                ),
                call(
                    expected_manifest_full_path,
                    expected_manifest_basename,
                    expected_manifest_mime,
                    logger=hybig.logger,
                    location=self.staging_location,
                    cfg=self.config,
                ),
            ]
        )

    @patch('harmony_service.adapter.TemporaryDirectory')
    @patch('hybig.browse.reproject')
    @patch('harmony_service.adapter.download')
    @patch('harmony_service.adapter.stage')
    def test_request_outside_crs_area_of_use(
        self, mock_stage, mock_download, mock_reproject, mock_temp_dir
    ):
        """Ensure a request for Antarctic data in a north polar CRS completes
        without error, but does not attempt reprojection or produce output.

        """
        mock_temp_dir.return_value.__enter__.return_value = self.temp_dir
        downloaded_file = self.temp_dir / 'input.tiff'

        with rasterio.open(
            downloaded_file,
            'w',
            driver='GTiff',
            count=1,
            height=300,
            width=200,
            dtype='uint8',
            crs='EPSG:3031',
            transform=from_origin(-300000, 600000, 1000, 1000),
        ) as dst:
            dst.write(np.ones((1, 300, 200), dtype='uint8'))

        mock_download.return_value = downloaded_file

        message = Message(
            {
                'accessToken': self.access_token,
                'callback': 'https://example.com/',
                'sources': [{'collection': 'C1234-EEDTEST', 'shortName': 'test'}],
                'stagingLocation': self.staging_location,
                'user': self.user,
                'format': {
                    'mime': 'image/png',
                    'crs': 'EPSG:3413',
                    'srs': {'epsg': 'EPSG:3413'},
                    'scaleExtent': {
                        'x': {'min': -4194304, 'max': 4194304},
                        'y': {'min': -4194304, 'max': 4194304},
                    },
                },
            }
        )

        hybig = BrowseImageGeneratorAdapter(
            message, config=self.config, catalog=self.input_stac
        )

        _, output_catalog = hybig.invoke()

        items = list(output_catalog.get_items())
        self.assertEqual(len(items), 1)
        self.assertDictEqual(items[0].assets, {})

        mock_download.assert_called_once()
        mock_reproject.assert_not_called()
        mock_stage.assert_not_called()

    @patch('harmony_service.adapter.download')
    def test_forbidden_download(self, mock_download):
        """A forbidden download will not succeed on retry, so should raise an
        exception that Harmony will not retry.

        """
        mock_download.side_effect = ForbiddenException('You are forbidden to download.')
        message = Message(
            {
                'sources': [{'collection': 'C1234-EEDTEST', 'shortName': 'test'}],
            }
        )

        hybig = BrowseImageGeneratorAdapter(
            message, config=self.config, catalog=self.input_stac
        )

        with self.assertRaisesRegex(
            HyBIGNoRetryError,
            ('You are forbidden to download.'),
        ) as context_manager:
            hybig.invoke()

        self.assertEqual(context_manager.exception.category, 'NoRetry')

    @patch('harmony_service.adapter.download')
    def test_download_server_error(self, mock_download):
        """A download that failed due to a server error is transient, so should
        raise an exception that Harmony will retry.

        """
        mock_download.side_effect = ServerException('Unable to download.')
        message = Message(
            {
                'sources': [{'collection': 'C1234-EEDTEST', 'shortName': 'test'}],
            }
        )

        hybig = BrowseImageGeneratorAdapter(
            message, config=self.config, catalog=self.input_stac
        )

        with self.assertRaisesRegex(
            HyBIGServiceError, 'Unable to download.'
        ) as context_manager:
            hybig.invoke()

        self.assertNotIsInstance(context_manager.exception, NoRetryException)
        self.assertEqual(context_manager.exception.category, SERVICE_NAME)

    @patch('harmony_service.adapter.TemporaryDirectory')
    @patch('harmony_service.adapter.download')
    def test_invalid_input_file(self, mock_download, mock_temp_dir):
        """An input that is not a GeoTIFF will not succeed on retry, so should
        raise an exception that Harmony will not retry.

        """
        mock_temp_dir.return_value.__enter__.return_value = self.temp_dir
        downloaded_file = self.temp_dir / 'input.tiff'
        downloaded_file.write_text('This is not a GeoTIFF.')
        mock_download.return_value = downloaded_file

        message = Message(
            {
                'sources': [{'collection': 'C1234-EEDTEST', 'shortName': 'test'}],
                'format': {'mime': 'image/png'},
            }
        )

        hybig = BrowseImageGeneratorAdapter(
            message, config=self.config, catalog=self.input_stac
        )

        with self.assertRaises(HyBIGNoRetryError) as context_manager:
            hybig.invoke()

        self.assertEqual(context_manager.exception.category, 'NoRetry')

    @patch('harmony_service.adapter.TemporaryDirectory')
    @patch('hybig.browse.reproject')
    @patch('harmony_service.adapter.download')
    @patch('harmony_service.adapter.stage')
    def test_staging_failure(
        self, mock_stage, mock_download, mock_reproject, mock_temp_dir
    ):
        """A failure to stage outputs in S3 is transient, so should raise an
        exception that Harmony will retry.

        """
        mock_temp_dir.return_value.__enter__.return_value = self.temp_dir
        downloaded_file = self.temp_dir / 'input.tiff'
        copy(self.red_tif_fixture, downloaded_file)
        mock_download.return_value = downloaded_file

        def fake_reproject(*args, **kwargs):
            """Simulate reproject landing data in the tile footprint."""
            kwargs['destination'][...] = 1

        mock_reproject.side_effect = fake_reproject
        mock_stage.side_effect = S3UploadFailedError('Failed to upload input.png')

        message = Message(
            {
                'sources': [{'collection': 'C1234-EEDTEST', 'shortName': 'test'}],
                'stagingLocation': self.staging_location,
                'format': {'mime': 'image/png'},
            }
        )

        hybig = BrowseImageGeneratorAdapter(
            message, config=self.config, catalog=self.input_stac
        )

        with self.assertRaisesRegex(
            HyBIGServiceError, 'Failed to upload input.png'
        ) as context_manager:
            hybig.invoke()

        self.assertNotIsInstance(context_manager.exception, NoRetryException)
        mock_stage.assert_called_once()
