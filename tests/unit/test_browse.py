"""Unit tests for browse module."""

import shutil
import tempfile
from logging import Logger, getLogger
from pathlib import Path
from unittest import TestCase
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import rasterio
from harmony_service_lib.message import Message as HarmonyMessage
from harmony_service_lib.message import Source as HarmonySource
from numpy.testing import assert_array_equal, assert_equal
from rasterio import Affine
from rasterio.coords import BoundingBox
from rasterio.crs import CRS
from rasterio.io import DatasetReader, DatasetWriter
from rasterio.warp import Resampling, reproject
from requests import HTTPError, Response

from hybig.browse import (
    MAX_WARP_THREADS,
    convert_multiband_to_raster,
    convert_singleband_to_raster,
    create_browse,
    create_browse_imagery,
    get_band_filename,
    get_band_groups,
    get_tiled_filename,
    output_image_file,
    output_world_file,
    process_tile,
    read_window_with_mask_and_scale,
    reprojected_output_is_empty,
    validate_file_crs,
    validate_file_type,
    warp_thread_count,
    write_georaster_as_browse,
)
from hybig.color_palette import ColorPalette
from hybig.color_utility import (
    OPAQUE,
    TRANSPARENT,
    convert_colormap_to_palette,
    get_color_palette,
    palette_from_remote_colortable,
)
from hybig.exceptions import HyBIGError
from hybig.sizes import GridParams
from tests.unit.utility import rasterio_test_file


class TestBrowse(TestCase):
    """A class testing the hybig.browse module."""

    @classmethod
    def setUpClass(cls):
        cls.logger = getLogger()

        cls.data = np.array(
            [
                [100, 200, 300, 400],
                [100, 200, 300, 400],
                [100, 200, 300, 400],
                [100, 200, 300, 400],
            ]
        ).astype('uint16')

        cls.levels = [100, 200, 300, 400]

        # R, G, B, A tuples
        red = (255, 0, 0, 255)
        yellow = (255, 255, 0, 255)
        green = (0, 255, 0, 255)
        blue = (0, 0, 255, 255)

        cls.colors = [red, yellow, green, blue]
        cls.colormap = {100: red, 200: yellow, 300: green, 400: blue}
        cls.random = np.random.default_rng()

    def setUp(self):
        self.tmp_dir = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp_dir)

    def test_create_browse_imagery_with_two_band_raster(self):
        """A 2-band raster produces a single red/green RGB output image."""
        two_band_raster = np.array(
            [
                [
                    [0, 104, 198, 255],
                    [0, 104, 198, 255],
                    [0, 104, 198, 255],
                    [0, 104, 198, 255],
                ],
                [
                    [0, 104, 198, 255],
                    [0, 104, 198, 255],
                    [0, 104, 198, 255],
                    [0, 104, 198, 255],
                ],
            ],
            dtype='uint8',
        )
        message = HarmonyMessage({'format': {'mime': 'image/png'}})
        mock_logger = MagicMock(spec=Logger)

        with rasterio_test_file(
            raster_data=two_band_raster,
            height=two_band_raster.shape[1],
            width=two_band_raster.shape[2],
            count=2,
            crs=CRS.from_string('EPSG:4326'),
            transform=Affine(90.0, 0.0, -180.0, 0.0, -45.0, 90.0),
        ) as test_tif_filename:
            out_file_list = create_browse_imagery(
                message, test_tif_filename, HarmonySource({}), None, mock_logger
            )

        # A single, ungrouped/untiled output series (no band identifier).
        self.assertEqual(len(out_file_list), 1)
        image_name, _world, _aux = out_file_list[0]
        self.assertEqual(image_name.name, f'{Path(test_tif_filename).stem}.png')

    @patch('hybig.browse.reproject')
    @patch('rasterio.open')
    def test_create_browse_imagery_with_mocks(self, rasterio_open_mock, reproject_mock):
        file_transform = Affine(90.0, 0.0, -180.0, 0.0, -45.0, 90.0)
        ds = Mock(spec=DatasetReader)

        dest_write_mock = Mock(spec=DatasetWriter)

        ds.read.return_value = self.data[np.newaxis, :, :]
        ds.driver = 'GTiff'
        ds.shape = (4, 4)
        ds.transform = file_transform
        ds.crs = CRS.from_string('EPSG:4326')
        ds.count = 1
        ds.colormap = Mock(side_effect=ValueError)
        ds.bounds = BoundingBox(-180.0, -90.0, 180.0, 90.0)
        ds.window_transform = Mock(return_value=file_transform)
        ds.nodatavals = (255,)
        ds.scales = (1,)
        ds.offsets = (0,)

        expected_raster = np.array(
            [
                [
                    [0, 85, 169, 254],
                    [0, 85, 169, 254],
                    [0, 85, 169, 254],
                    [0, 85, 169, 254],
                ],
            ],
            dtype='uint8',
        )

        rasterio_open_mock.return_value.__enter__.side_effect = [
            ds,
            dest_write_mock,
        ]

        message = HarmonyMessage({'format': {'mime': 'JPEG'}})

        # More detailed traceback for this test since it's end-to-end
        try:
            out_file_list = create_browse_imagery(
                message,
                str(self.tmp_dir / 'input_file_path'),
                HarmonySource({}),
                None,
                self.logger,
            )
        except HyBIGError as e:
            import traceback

            print('\n=== Full Traceback ===')
            traceback.print_exc()
            print('\n=== Exception Chain ===')
            print(f'HyBIGError: {e}')
            if e.__cause__:
                print(f'Caused by: {type(e.__cause__).__name__}: {e.__cause__}')
            raise

        # Ensure tiling logic was not called:
        self.assertEqual(len(out_file_list), 1)

        actual_image, actual_world, actual_aux = out_file_list[0]

        target_transform = Affine(90.0, 0.0, -180.0, 0.0, -45.0, 90.0)

        # For JPEG output with 1-band input, we convert to a 3-band RGB raster
        # and reproject all bands in a single call.
        self.assertEqual(reproject_mock.call_count, 1)

        # The 3 RGB bands are identical copies of the greyscale band.
        expected_source = np.concatenate(
            [expected_raster, expected_raster, expected_raster], axis=0
        )
        # reproject is mocked, so the destination is left as the zeros
        # allocated by get_destination.
        expected_destination = np.zeros((3, ds.shape[0], ds.shape[1]), dtype='uint8')

        actual_call = reproject_mock.call_args
        np.testing.assert_array_equal(
            actual_call.kwargs['source'], expected_source, strict=True
        )
        np.testing.assert_array_equal(
            actual_call.kwargs['destination'], expected_destination, strict=True
        )
        self.assertEqual(actual_call.kwargs['src_transform'], file_transform)
        self.assertEqual(actual_call.kwargs['src_crs'], ds.crs)
        self.assertEqual(actual_call.kwargs['dst_transform'], target_transform)
        self.assertEqual(actual_call.kwargs['dst_crs'], CRS.from_string('EPSG:4326'))
        self.assertEqual(actual_call.kwargs['dst_nodata'], 0)  # TRANSPARENT
        self.assertEqual(actual_call.kwargs['resampling'], Resampling.nearest)
        # Reprojection runs multithreaded to speed up large jobs.
        self.assertEqual(actual_call.kwargs['num_threads'], warp_thread_count())

        self.assertEqual(
            (self.tmp_dir / 'input_file_path.jpg').resolve(), actual_image.resolve()
        )
        self.assertEqual(
            (self.tmp_dir / 'input_file_path.jgw').resolve(), actual_world.resolve()
        )
        self.assertEqual(
            (self.tmp_dir / 'input_file_path.jpg.aux.xml').resolve(),
            actual_aux.resolve(),
        )

    @patch('rasterio.open')
    def test_create_browse_imagery_excludes_all_nan_tiles(self, rasterio_open_mock):
        """Test that all-NaN tiles are excluded from the returned file list.

        When every pixel in the source window is NaN, process_tile should skip
        writing output for that tile and it should not appear in the returned
        list of (image, world, aux_xml) tuples.
        """
        file_transform = Affine(90.0, 0.0, -180.0, 0.0, -45.0, 90.0)
        ds = Mock(spec=DatasetReader)
        ds.read.return_value = np.full((1, 4, 4), np.nan, dtype='float64')
        ds.driver = 'GTiff'
        ds.shape = (4, 4)
        ds.transform = file_transform
        ds.crs = CRS.from_string('EPSG:4326')
        ds.count = 1
        ds.colormap = Mock(side_effect=ValueError)
        ds.bounds = BoundingBox(-180.0, -90.0, 180.0, 90.0)
        ds.window_transform = Mock(return_value=file_transform)
        ds.nodatavals = (None,)
        ds.scales = (1,)
        ds.offsets = (0,)

        rasterio_open_mock.return_value.__enter__.return_value = ds

        message = HarmonyMessage({'format': {'mime': 'image/png'}})
        mock_logger = MagicMock(spec=Logger)

        out_file_list = create_browse_imagery(
            message,
            str(self.tmp_dir / 'input_file_path'),
            HarmonySource({}),
            None,
            mock_logger,
        )

        self.assertEqual(len(out_file_list), 0)
        mock_logger.info.assert_any_call(
            f'Skipping all-NaN tile: {self.tmp_dir / "input_file_path.png"}'
        )

    def test_read_window_with_mask_and_scale_passes_out_shape(self):
        """Test that the out_shape parameter is forwarded to src_ds.read."""
        ds = Mock(spec=DatasetReader)
        window = MagicMock()
        ds.read.return_value = np.ones((1, 2, 4), dtype='float64')
        ds.count = 1
        ds.nodatavals = (None,)
        ds.scales = (1,)
        ds.offsets = (0,)

        out_shape = (1, 2, 4)
        result = read_window_with_mask_and_scale(ds, window, out_shape=out_shape)

        ds.read.assert_called_once_with([1], window=window, out_shape=out_shape)
        self.assertEqual(result.shape, (1, 2, 4))

    def test_read_window_with_mask_and_scale_without_out_shape(self):
        """Test that without out_shape, src_ds.read is called without it."""
        ds = Mock(spec=DatasetReader)
        window = MagicMock()
        ds.read.return_value = np.ones((1, 4, 4), dtype='float64')
        ds.count = 1
        ds.nodatavals = (None,)
        ds.scales = (1,)
        ds.offsets = (0,)

        result = read_window_with_mask_and_scale(ds, window)

        ds.read.assert_called_once_with([1], window=window)
        self.assertEqual(result.shape, (1, 4, 4))

    @patch('hybig.browse.reproject')
    @patch('rasterio.open')
    def test_process_tile_full_res_when_resolutions_match(
        self, rasterio_open_mock, reproject_mock
    ):
        """Test process_tile reads at full resolution when source matches
        output resolution.
        """
        src_affine = Affine(90.0, 0.0, -180.0, 0.0, -45.0, 90.0)
        ds = Mock(spec=DatasetReader)
        ds.crs = CRS.from_string('EPSG:4326')
        ds.transform = src_affine
        ds.shape = (4, 4)
        ds.count = 1
        ds.nodatavals = (None,)
        ds.scales = (1,)
        ds.offsets = (0,)
        ds.read.return_value = np.array(
            [
                [
                    [0, 85, 170, 255],
                    [0, 85, 170, 255],
                    [0, 85, 170, 255],
                    [0, 85, 170, 255],
                ]
            ],
            dtype='float64',
        )
        ds.window_transform.return_value = src_affine

        dest_write_mock = Mock(spec=DatasetWriter)
        rasterio_open_mock.return_value.__enter__.return_value = dest_write_mock

        # Output: same 90°/45° pixels as source — no downsampling expected
        grid_params = GridParams(
            {
                'height': 4,
                'width': 4,
                'crs': CRS.from_string('EPSG:4326'),
                'transform': src_affine,
            }
        )

        result = process_tile(
            ds,
            [1],
            grid_params,
            None,
            'PNG',
            self.tmp_dir / 'output.png',
            self.tmp_dir / 'output.pgw',
            self.logger,
        )

        self.assertTrue(result)

        # read_width  = min(4, round(4 * 90/90)) = 4  (no downsampling)
        # read_height = min(4, round(4 * 45/45)) = 4
        ds.read.assert_called_once()
        read_kwargs = ds.read.call_args.kwargs
        self.assertIn('out_shape', read_kwargs)
        _bands, read_height, read_width = read_kwargs['out_shape']
        self.assertEqual(read_width, 4)
        self.assertEqual(read_height, 4)

        # src_transform should be unchanged (scale factor of 1.0)
        self.assertEqual(reproject_mock.call_count, 1)
        actual_src_transform = reproject_mock.call_args.kwargs['src_transform']
        self.assertEqual(actual_src_transform, src_affine)

    @patch('rasterio.open')
    def test_process_tile_returns_false_for_all_nan_window(self, rasterio_open_mock):
        """Test process_tile returns False and skips output for all-NaN windows.

        If the portion of the source dataset that overlaps a tile contains only
        NaN values (no valid data), the tile should be skipped: no output image
        or world file is written, the logger records the skip, and the function
        returns False.
        """
        src_affine = Affine(90.0, 0.0, -180.0, 0.0, -45.0, 90.0)
        ds = Mock(spec=DatasetReader)
        ds.crs = CRS.from_string('EPSG:4326')
        ds.transform = src_affine
        ds.shape = (4, 4)
        ds.count = 1
        ds.nodatavals = (None,)
        ds.scales = (1,)
        ds.offsets = (0,)
        ds.read.return_value = np.full((1, 4, 4), np.nan, dtype='float64')
        ds.window_transform.return_value = src_affine

        mock_logger = MagicMock(spec=Logger)

        grid_params = GridParams(
            {
                'height': 4,
                'width': 4,
                'crs': CRS.from_string('EPSG:4326'),
                'transform': src_affine,
            }
        )

        result = process_tile(
            ds,
            [1],
            grid_params,
            None,
            'PNG',
            self.tmp_dir / 'output.png',
            self.tmp_dir / 'output.pgw',
            mock_logger,
        )

        self.assertFalse(result)
        rasterio_open_mock.assert_not_called()
        mock_logger.info.assert_called_with(
            f'Skipping all-NaN tile: {self.tmp_dir / "output.png"}'
        )

    def test_warp_thread_count_is_bounded(self):
        """Thread count is between 1 and MAX_WARP_THREADS."""
        count = warp_thread_count()
        self.assertGreaterEqual(count, 1)
        self.assertLessEqual(count, MAX_WARP_THREADS)

    def test_reprojected_output_is_empty(self):
        """Test reprojected_output_is_empty across output types."""
        # Paletted single-band: every cell holds the fill index -> empty.
        color_map = {np.uint8(0): (0, 0, 0, 0), np.uint8(1): (255, 0, 0, 255)}
        all_fill = np.full((1, 4, 4), 3, dtype='uint8')
        self.assertTrue(reprojected_output_is_empty(all_fill, 3, color_map))

        # Paletted single-band: one valid cell -> not empty.
        one_valid = all_fill.copy()
        one_valid[0, 0, 0] = 1
        self.assertFalse(reprojected_output_is_empty(one_valid, 3, color_map))

        # RGBA: all bands equal the fill (TRANSPARENT) -> empty.
        rgba = np.zeros((4, 4, 4), dtype='uint8')
        self.assertTrue(reprojected_output_is_empty(rgba, TRANSPARENT, None))

        # RGBA: an opaque alpha somewhere -> not empty.
        rgba[3, 0, 0] = OPAQUE
        self.assertFalse(reprojected_output_is_empty(rgba, TRANSPARENT, None))

        # 3-band RGB (JPEG, no alpha or index) -> never treated as empty.
        rgb = np.zeros((3, 4, 4), dtype='uint8')
        self.assertFalse(reprojected_output_is_empty(rgb, TRANSPARENT, None))

    @patch('hybig.browse.reproject')
    def test_write_georaster_skips_empty_reprojected_tile(self, reproject_mock):
        """A tile that is all fill after reprojection writes no files.

        The source read window is a buffered superset of the tile footprint, so
        it can contain valid data that maps entirely outside the tile. When
        that happens every reprojected cell is the fill value; no image or
        world file should be written and the function returns False.
        """

        def fill_with_nodata(*_args, **kwargs):
            kwargs['destination'][...] = kwargs['dst_nodata']

        reproject_mock.side_effect = fill_with_nodata

        raster = np.ones((1, 4, 4), dtype='uint8')
        color_map = {np.uint8(idx): (0, 0, 0, 0) for idx in range(5)}
        grid_params = GridParams(
            {
                'height': 4,
                'width': 4,
                'crs': CRS.from_string('EPSG:4326'),
                'transform': Affine(90.0, 0.0, -180.0, 0.0, -45.0, 90.0),
            }
        )
        out_image = self.tmp_dir / 'empty.png'
        out_world = self.tmp_dir / 'empty.pgw'
        mock_logger = MagicMock(spec=Logger)

        result = write_georaster_as_browse(
            raster,
            CRS.from_string('EPSG:4326'),
            Affine.identity(),
            color_map,
            4,
            grid_params,
            mock_logger,
            driver='PNG',
            out_file_name=out_image,
            out_world_name=out_world,
        )

        self.assertFalse(result)
        self.assertFalse(out_image.exists())
        self.assertFalse(out_world.exists())
        mock_logger.info.assert_called_with(
            f'Skipping empty reprojected tile: {out_image}'
        )

    @patch('hybig.browse.reproject')
    def test_write_georaster_writes_nonempty_reprojected_tile(self, reproject_mock):
        """A tile with data after reprojection is written and returns True."""

        def fill_with_data(*_args, **kwargs):
            kwargs['destination'][...] = 1

        reproject_mock.side_effect = fill_with_data

        raster = np.ones((1, 4, 4), dtype='uint8')
        color_map = {np.uint8(idx): (0, 0, 0, 255) for idx in range(5)}
        grid_params = GridParams(
            {
                'height': 4,
                'width': 4,
                'crs': CRS.from_string('EPSG:4326'),
                'transform': Affine(90.0, 0.0, -180.0, 0.0, -45.0, 90.0),
            }
        )
        out_image = self.tmp_dir / 'data.png'
        out_world = self.tmp_dir / 'data.pgw'

        result = write_georaster_as_browse(
            raster,
            CRS.from_string('EPSG:4326'),
            Affine.identity(),
            color_map,
            4,
            grid_params,
            MagicMock(spec=Logger),
            driver='PNG',
            out_file_name=out_image,
            out_world_name=out_world,
        )

        self.assertTrue(result)
        self.assertTrue(out_image.exists())
        self.assertTrue(out_world.exists())

    @patch('hybig.browse.reproject')
    def test_write_georaster_uses_requested_resampling(self, reproject_mock):
        """The requested resampling method is passed to reproject."""
        raster = np.ones((1, 4, 4), dtype='uint8')
        color_map = {np.uint8(idx): (0, 0, 0, 255) for idx in range(5)}
        grid_params = GridParams(
            {
                'height': 4,
                'width': 4,
                'crs': CRS.from_string('EPSG:4326'),
                'transform': Affine(90.0, 0.0, -180.0, 0.0, -45.0, 90.0),
            }
        )

        write_georaster_as_browse(
            raster,
            CRS.from_string('EPSG:4326'),
            Affine.identity(),
            color_map,
            4,
            grid_params,
            MagicMock(spec=Logger),
            driver='PNG',
            out_file_name=self.tmp_dir / 'data.png',
            out_world_name=self.tmp_dir / 'data.pgw',
            resampling=Resampling.bilinear,
        )

        actual_kwargs = reproject_mock.call_args.kwargs
        self.assertEqual(actual_kwargs['resampling'], Resampling.bilinear)
        self.assertNotIn('src_alpha', actual_kwargs)
        self.assertNotIn('dst_alpha', actual_kwargs)

    @patch('hybig.browse.reproject')
    def test_write_georaster_rgba_alpha_weighting(self, reproject_mock):
        """Interpolated RGBA rasters are weighted by their alpha band.

        Nearest neighbor resampling does not blend pixels, so the alpha band
        is only used when interpolating.
        """
        raster = np.full((4, 4, 4), OPAQUE, dtype='uint8')
        grid_params = GridParams(
            {
                'height': 4,
                'width': 4,
                'crs': CRS.from_string('EPSG:4326'),
                'transform': Affine(90.0, 0.0, -180.0, 0.0, -45.0, 90.0),
            }
        )

        test_args = [
            (Resampling.nearest, False),
            (Resampling.bilinear, True),
            (Resampling.cubic, True),
        ]
        for resampling, expect_alpha in test_args:
            with self.subTest(resampling=resampling):
                reproject_mock.reset_mock()
                write_georaster_as_browse(
                    raster,
                    CRS.from_string('EPSG:4326'),
                    Affine.identity(),
                    None,
                    TRANSPARENT,
                    grid_params,
                    MagicMock(spec=Logger),
                    driver='PNG',
                    out_file_name=self.tmp_dir / 'rgba.png',
                    out_world_name=self.tmp_dir / 'rgba.pgw',
                    resampling=resampling,
                )

                actual_kwargs = reproject_mock.call_args.kwargs
                self.assertEqual(actual_kwargs['resampling'], resampling)
                if expect_alpha:
                    self.assertEqual(actual_kwargs['src_alpha'], 4)
                    self.assertEqual(actual_kwargs['dst_alpha'], 4)
                else:
                    self.assertNotIn('src_alpha', actual_kwargs)
                    self.assertNotIn('dst_alpha', actual_kwargs)

    @patch('hybig.browse.reproject', wraps=reproject)
    def test_process_tile_resamples_single_band_data_before_colorizing(
        self, reproject_mock
    ):
        """Single-band data is interpolated before the palette is applied.

        Interpolating palette indices would produce colors unrelated to the
        data, so with bilinear resampling the source data values are
        reprojected (NaN marking missing data), then colorized on the target
        grid with no second reprojection.
        """
        # A 2x2 source of 2 degree pixels, upsampled to a 4x4 grid of 1 degree
        # pixels. The top right pixel is missing.
        src_transform = Affine(2.0, 0.0, 0.0, 0.0, -2.0, 4.0)
        source_data = np.array([[[0.0, np.nan], [0.0, 10.0]]], dtype='float32')
        source_file = self.tmp_dir / 'source.tif'
        with rasterio.open(
            source_file,
            'w',
            driver='GTiff',
            height=2,
            width=2,
            count=1,
            dtype='float32',
            crs=CRS.from_string('EPSG:4326'),
            transform=src_transform,
            nodata=np.nan,
        ) as dst:
            dst.write(source_data)

        grid_params = GridParams(
            {
                'height': 4,
                'width': 4,
                'crs': CRS.from_string('EPSG:4326'),
                'transform': Affine(1.0, 0.0, 0.0, 0.0, -1.0, 4.0),
            }
        )
        palette = convert_colormap_to_palette(
            {0: (0, 0, 0, 255), 5: (128, 128, 128, 255), 10: (255, 255, 255, 255)}
        )
        out_file = self.tmp_dir / 'output.png'

        with rasterio.open(source_file) as src_ds:
            result = process_tile(
                src_ds,
                [1],
                grid_params,
                palette,
                'PNG',
                out_file,
                self.tmp_dir / 'output.pgw',
                self.logger,
                resampling=Resampling.bilinear,
            )

        self.assertTrue(result)

        # Only the data reprojection is performed.
        self.assertEqual(reproject_mock.call_count, 1)
        actual_kwargs = reproject_mock.call_args.kwargs
        self.assertEqual(actual_kwargs['resampling'], Resampling.bilinear)
        self.assertTrue(np.isnan(actual_kwargs['src_nodata']))
        self.assertTrue(np.isnan(actual_kwargs['dst_nodata']))
        self.assertTrue(np.issubdtype(actual_kwargs['source'].dtype, np.floating))

        with rasterio.open(out_file) as output:
            self.assertEqual(output.count, 1)
            output_data = output.read(1)
            output_colormap = output.colormap(1)

        # The output is still paletted, and the interpolated middle palette
        # entry (only present in the data through interpolation) is used.
        self.assertIn(1, output_data)
        self.assertEqual(output_colormap[1], (128, 128, 128, 255))
        # The missing source pixel remains transparent.
        self.assertEqual(output_colormap[output_data[0, 3]][3], 0)

    def test_create_browse_imagery_smooths_with_interpolation(self):
        """Bilinear interpolation produces a smoother image than nearest."""
        source_data = np.tile(np.arange(8, dtype='float32'), (1, 4, 1)) * 10
        source_file = self.tmp_dir / 'source.tif'
        with rasterio.open(
            source_file,
            'w',
            driver='GTiff',
            height=4,
            width=8,
            count=1,
            dtype='float32',
            crs=CRS.from_string('EPSG:4326'),
            transform=Affine(45.0, 0.0, -180.0, 0.0, -45.0, 90.0),
        ) as dst:
            dst.write(source_data)

        unique_values = {}
        for interpolation in ['Nearest Neighbor', 'Bilinear']:
            work_dir = self.tmp_dir / interpolation.replace(' ', '_')
            work_dir.mkdir()
            input_file = work_dir / 'input.tif'
            shutil.copy(source_file, input_file)
            message = HarmonyMessage(
                {
                    'format': {
                        'mime': 'image/png',
                        'crs': {'epsg': 'EPSG:4326'},
                        'srs': {'epsg': 'EPSG:4326'},
                        'scaleExtent': {
                            'x': {'min': -180, 'max': 180},
                            'y': {'min': -90, 'max': 90},
                        },
                        'width': 64,
                        'height': 32,
                        'interpolation': interpolation,
                    }
                }
            )
            out_file_list = create_browse_imagery(
                message, str(input_file), HarmonySource({}), None, self.logger
            )
            with rasterio.open(out_file_list[0][0]) as output:
                unique_values[interpolation] = len(np.unique(output.read(1)))

        self.assertEqual(unique_values['Nearest Neighbor'], 8)
        self.assertGreater(unique_values['Bilinear'], 8)

    def test_create_browse_imagery_unsupported_interpolation(self):
        """Unsupported interpolation methods raise before reading the input."""
        message = HarmonyMessage(
            {
                'format': {
                    'mime': 'image/png',
                    'interpolation': 'Elliptical-weighted averaging',
                }
            }
        )
        with patch('rasterio.open') as rasterio_open_mock:
            with self.assertRaisesRegex(HyBIGError, 'is not supported by HyBIG'):
                create_browse_imagery(
                    message,
                    str(self.tmp_dir / 'input.tif'),
                    HarmonySource({}),
                    None,
                    self.logger,
                )

        rasterio_open_mock.assert_not_called()

    def test_convert_singleband_to_raster_without_colortable(self):
        """Tests scale_grey_1band."""
        return_data = np.copy(self.data).astype('float64')
        return_data[0][1] = np.nan
        return_data = return_data[np.newaxis, :, :]
        # ds = DataArray(return_data).expand_dims('band')

        expected_raster = np.array(
            [
                [
                    [0, 255, 169, 254],
                    [0, 85, 169, 254],
                    [0, 85, 169, 254],
                    [0, 85, 169, 254],
                ],
            ],
            dtype='uint8',
        )
        actual_raster, _, _ = convert_singleband_to_raster(return_data, None)
        assert_array_equal(expected_raster, actual_raster, strict=True)

    def test_convert_singleband_to_raster_with_colormap(self):
        expected_raster = np.array(
            [
                [  # singleband paletted
                    [0, 1, 2, 3],
                    [0, 1, 2, 3],
                    [0, 1, 2, 3],
                    [0, 1, 2, 3],
                ],
            ],
            dtype='uint8',
        )
        expected_palette = {
            0: (255, 0, 0, 255),  # red
            1: (255, 255, 0, 255),  # yellow
            2: (0, 255, 0, 255),  # green
            3: (0, 0, 255, 255),  # blue
            4: (0, 0, 0, 0),  # alpha
        }
        # Read down: red, yellow, green, blue
        image_palette = convert_colormap_to_palette(self.colormap)
        # functional equivalent of DataArray().expand_dims("bands")
        actual_raster, actual_palette, _ = convert_singleband_to_raster(
            self.data[np.newaxis, :, :], image_palette
        )
        assert_array_equal(expected_raster, actual_raster, strict=True)
        assert_equal(expected_palette, actual_palette)

    def test_convert_singleband_to_raster_with_colormap_and_bad_data(self):
        data_array = np.array(self.data, dtype='float')
        data_array[0, 0] = np.nan
        data_array = data_array[np.newaxis, :, :]
        nv_color = (10, 20, 30, 40)

        # Read the image down: red, yellow, green, blue
        expected_raster = np.array(
            [
                [  # singleband paletted
                    [0, 2, 3, 4],
                    [1, 2, 3, 4],
                    [1, 2, 3, 4],
                    [1, 2, 3, 4],
                ],
            ],
            dtype='uint8',
        )
        expected_palette = {
            0: (10, 20, 30, 40),  # nv
            1: (255, 0, 0, 255),  # red
            2: (255, 255, 0, 255),  # yellow
            3: (0, 255, 0, 255),  # green
            4: (0, 0, 255, 255),  # blue
        }

        colormap = {**self.colormap, 'nv': nv_color}

        image_palette = convert_colormap_to_palette(colormap)
        actual_raster, actual_palette, _ = convert_singleband_to_raster(
            data_array, image_palette
        )
        assert_array_equal(expected_raster, actual_raster, strict=True)
        assert_equal(expected_palette, actual_palette)

    def test_convert_uint16_3_multiband_to_raster(self):
        """Test that uint16 input scales the output."""
        bad_data = np.copy(self.data).astype('float64')
        bad_data[1][1] = np.nan
        bad_data[1][2] = np.nan
        data_array = np.stack([self.data, bad_data, self.data]).astype('float64')

        expected_raster = np.array(
            [
                [
                    [0, 85, 170, 255],
                    [0, 85, 170, 255],
                    [0, 85, 170, 255],
                    [0, 85, 170, 255],
                ],
                [
                    [0, 85, 170, 255],
                    [0, 0, 0, 255],
                    [0, 85, 170, 255],
                    [0, 85, 170, 255],
                ],
                [
                    [0, 85, 170, 255],
                    [0, 85, 170, 255],
                    [0, 85, 170, 255],
                    [0, 85, 170, 255],
                ],
                [
                    [OPAQUE, OPAQUE, OPAQUE, OPAQUE],
                    [OPAQUE, TRANSPARENT, TRANSPARENT, OPAQUE],
                    [OPAQUE, OPAQUE, OPAQUE, OPAQUE],
                    [OPAQUE, OPAQUE, OPAQUE, OPAQUE],
                ],
            ],
            dtype='uint8',
        )

        actual_raster = convert_multiband_to_raster(data_array)
        assert_array_equal(expected_raster, actual_raster, strict=True)

    def test_convert_uint8_3_multiband_to_raster(self):
        """Ensure valid data is unchanged when input is uint8."""
        scale_data = np.array(
            [
                [10, 200, 30, 40],
                [10, np.nan, np.nan, 40],
                [10, 200, 30, 40],
                [10, 200, 30, 40],
            ]
        ).astype('float32')

        data_array = np.stack([scale_data, scale_data, scale_data]).astype('float64')

        expected_data = scale_data.copy()
        expected_data[1][1] = 0
        expected_data[1][2] = 0

        expected_raster = np.array(
            [
                expected_data,
                expected_data,
                expected_data,
                [
                    [OPAQUE, OPAQUE, OPAQUE, OPAQUE],
                    [OPAQUE, TRANSPARENT, TRANSPARENT, OPAQUE],
                    [OPAQUE, OPAQUE, OPAQUE, OPAQUE],
                    [OPAQUE, OPAQUE, OPAQUE, OPAQUE],
                ],
            ],
            dtype='uint8',
        )

        actual_raster = convert_multiband_to_raster(data_array)
        assert_array_equal(expected_raster, actual_raster, strict=True)

    def test_convert_4_multiband_uint8_to_raster(self):
        """4-band 'uint8' images are returned unchanged."""
        r_data = np.array(
            [
                [10, 200, 30, 40],
                [10, 200, 30, 40],
                [10, 200, 30, 40],
                [10, 200, 30, 40],
            ]
        ).astype('uint8')

        g_data = r_data.copy()
        b_data = r_data.copy()

        a_data = np.ones_like(r_data) * 255
        a_data[0, 0] = 0

        data_array = np.stack([r_data, g_data, b_data, a_data])

        expected_raster = data_array

        actual_raster = convert_multiband_to_raster(data_array)
        assert_array_equal(expected_raster, actual_raster, strict=True)

    def test_convert_4_multiband_uint16_to_raster(self):
        """4-band 'uint16' images are scaled if their range exceeds 255."""
        r_data = np.array(
            [
                [10, 200, 300, 400],
                [10, 200, 300, 400],
                [10, 200, 300, 400],
                [10, 200, 300, 400],
            ]
        ).astype('uint16')
        g_data = r_data.copy()
        b_data = r_data.copy()

        a_data = np.ones_like(self.data) * OPAQUE
        a_data[0, 0] = TRANSPARENT

        data_array = np.stack([r_data, g_data, b_data, a_data])

        # expect the input data to have the data values from 0 to 400 to be
        # scaled into the range 0 to 255.
        expected_raster = np.around(
            np.interp(data_array, (0, 400), (0.0, 1.0)) * 255.0
        ).astype('uint8')

        actual_raster = convert_multiband_to_raster(data_array)
        assert_array_equal(expected_raster, actual_raster, strict=True)

    def test_convert_4_multiband_masked_to_raster(self):
        """4-band images are returned with nan -> 0"""
        nan = np.nan
        input_array = np.array(
            [
                [
                    [nan, nan, nan, 234.0],
                    [nan, nan, nan, 225.0],
                    [nan, nan, 255.0, 215.0],
                    [nan, nan, 217.0, 255.0],
                ],
                [
                    [nan, nan, nan, 255.0],
                    [nan, nan, nan, 255.0],
                    [nan, nan, 255.0, 255.0],
                    [nan, nan, 255.0, 255.0],
                ],
                [
                    [nan, nan, nan, 234.0],
                    [nan, nan, nan, 225.0],
                    [nan, nan, 255.0, 215.0],
                    [nan, nan, 217.0, 255.0],
                ],
                [
                    [0.0, 0.0, 0.0, 255.0],
                    [0.0, 0.0, 0.0, 255.0],
                    [0.0, 0.0, 255.0, 255.0],
                    [0.0, 0.0, 255.0, 255.0],
                ],
            ],
            dtype=np.float32,
        )

        expected_raster = np.array(
            [
                [
                    [0, 0, 0, 234],
                    [0, 0, 0, 225],
                    [0, 0, 255, 215],
                    [0, 0, 217, 255],
                ],
                [
                    [0, 0, 0, 255],
                    [0, 0, 0, 255],
                    [0, 0, 255, 255],
                    [0, 0, 255, 255],
                ],
                [
                    [0, 0, 0, 234],
                    [0, 0, 0, 225],
                    [0, 0, 255, 215],
                    [0, 0, 217, 255],
                ],
                [
                    [0, 0, 0, 255],
                    [0, 0, 0, 255],
                    [0, 0, 255, 255],
                    [0, 0, 255, 255],
                ],
            ],
            dtype=np.uint8,
        )

        actual_raster = convert_multiband_to_raster(input_array)
        assert_array_equal(expected_raster, actual_raster, strict=True)

    def test_convert_2_multiband_to_raster(self):
        """2-band input becomes red/green RGBA with an empty blue channel."""
        red = np.array(
            [
                [10, 200, 30, 40],
                [10, np.nan, np.nan, 40],
                [10, 200, 30, 40],
                [10, 200, 30, 40],
            ]
        ).astype('float64')
        green = red.copy()

        data_array = np.stack([red, green]).astype('float64')

        # Red and green carry the (uint8) input; NaN fills to 0. Blue is empty.
        expected_channel = np.array(
            [
                [10, 200, 30, 40],
                [10, 0, 0, 40],
                [10, 200, 30, 40],
                [10, 200, 30, 40],
            ],
            dtype='uint8',
        )
        empty_blue = np.zeros((4, 4), dtype='uint8')
        expected_alpha = np.array(
            [
                [OPAQUE, OPAQUE, OPAQUE, OPAQUE],
                [OPAQUE, TRANSPARENT, TRANSPARENT, OPAQUE],
                [OPAQUE, OPAQUE, OPAQUE, OPAQUE],
                [OPAQUE, OPAQUE, OPAQUE, OPAQUE],
            ],
            dtype='uint8',
        )
        expected_raster = np.stack(
            [expected_channel, expected_channel, empty_blue, expected_alpha]
        )

        actual_raster = convert_multiband_to_raster(data_array)
        assert_array_equal(expected_raster, actual_raster, strict=True)

    def test_convert_5_multiband_to_raster(self):
        data_array = np.stack([self.data, self.data, self.data, self.data, self.data])

        with self.assertRaises(HyBIGError) as excepted:
            convert_multiband_to_raster(data_array)

        self.assertEqual(
            excepted.exception.message,
            'Cannot create image from 5 band image. Expecting 2, 3 or 4 bands.',
        )

    def test_get_color_palette_map_exists_source_does_not(self):
        ds = Mock(DatasetReader)
        ds.colormap.return_value = self.colormap
        ds.get_nodatavals.return_value = ()

        lines = [
            '100 255 0 0 255',
            '200 255 255 0 255',
            '300 0 255 0 255',
            '400 0 0 255 255',
        ]

        expected_palette = ColorPalette()
        expected_palette.read_file_txt(lines=lines)

        actual_palette = get_color_palette(ds, HarmonySource({}))

        self.assertEqual(expected_palette, actual_palette)

    def test_get_color_palette_source_and_map_do_not_exist(self):
        """get_color_palette returns None

        when source, Item and geotiff have no color information.
        """
        ds = Mock(DatasetReader)
        ds.colormap.side_effect = ValueError

        self.assertIsNone(get_color_palette(ds, HarmonySource({}), None))

    def test_output_image_file(self):
        input_filename = Path('/path/to/some.tiff')

        with self.subTest('with default driver [PNG]'):
            expected_image_file = Path('/path/to/some.png')

            actual_image_file = output_image_file(input_filename)
            self.assertEqual(expected_image_file, actual_image_file)

        with self.subTest('With JPEG driver'):
            expected_image_file = Path('/path/to/some.jpg')

            actual_image_file = output_image_file(input_filename, driver='JPEG')
            self.assertEqual(expected_image_file, actual_image_file)

    def test_output_world_file(self):
        input_filename = Path('/path/to/some.tiff')

        with self.subTest('default driver [PNG]'):
            expected_world_file = Path('/path/to/some.pgw')
            actual_world_file = output_world_file(input_filename)
            self.assertEqual(expected_world_file, actual_world_file)

        with self.subTest('JPEG driver'):
            expected_world_file = Path('/path/to/some.jgw')
            actual_world_file = output_world_file(input_filename, driver='JPEG')
            self.assertEqual(expected_world_file, actual_world_file)

    def test_get_tiled_filename(self):
        filename = Path('/path/to/some/location.png')

        with self.subTest('no locator'):
            actual_filename = get_tiled_filename(filename)
            self.assertEqual(filename, actual_filename)

        with self.subTest('with locator'):
            locator = {'row': 1, 'col': 10}
            expected_filename = Path('/path/to/some/location.r01c10.png')
            actual_filename = get_tiled_filename(filename, locator)
            self.assertEqual(expected_filename, actual_filename)

    def test_get_band_groups(self):
        """Bands map onto output series based on the source band count."""
        with self.subTest('1 band -> single grouped series'):
            self.assertEqual(get_band_groups(1), [[1]])

        with self.subTest('2 bands -> single grouped series'):
            self.assertEqual(get_band_groups(2), [[1, 2]])

        with self.subTest('3 bands -> single grouped series'):
            self.assertEqual(get_band_groups(3), [[1, 2, 3]])

        with self.subTest('4 bands -> single grouped series'):
            self.assertEqual(get_band_groups(4), [[1, 2, 3, 4]])

        with self.subTest('5 bands -> one single-band series per band'):
            self.assertEqual(get_band_groups(5), [[1], [2], [3], [4], [5]])

        with self.subTest('0 bands raises'):
            with self.assertRaisesRegex(
                HyBIGError, 'incorrect number of bands for image: 0'
            ):
                get_band_groups(0)

    def test_get_band_filename(self):
        filename = Path('/path/to/some/location.png')

        with self.subTest('4 or fewer bands is unchanged'):
            self.assertEqual(get_band_filename(filename, [1], 4), filename)

        with self.subTest('more than 4 bands adds a 0-indexed identifier'):
            # band_group holds 1-based indices; band 2 -> 0-indexed suffix .z01
            self.assertEqual(
                get_band_filename(filename, [2], 5),
                Path('/path/to/some/location.z01.png'),
            )

        with self.subTest('band identifier combines with tile locator'):
            band_filename = get_band_filename(filename, [2], 5)
            tiled = get_tiled_filename(band_filename, {'row': 1, 'col': 10})
            self.assertEqual(tiled, Path('/path/to/some/location.z01.r01c10.png'))

    def test_create_browse_imagery_with_more_than_four_bands(self):
        """A raster with >4 bands produces one output image series per band."""
        band_count = 5
        raster_data = np.tile(
            np.array([[0, 64, 128, 255]], dtype='uint8'), (band_count, 4, 1)
        )
        message = HarmonyMessage({'format': {'mime': 'image/png'}})
        mock_logger = MagicMock(spec=Logger)

        with rasterio_test_file(
            raster_data=raster_data,
            height=4,
            width=4,
            count=band_count,
            crs=CRS.from_string('EPSG:4326'),
            transform=Affine(90.0, 0.0, -180.0, 0.0, -45.0, 90.0),
        ) as test_tif_filename:
            out_file_list = create_browse_imagery(
                message, test_tif_filename, HarmonySource({}), None, mock_logger
            )

        # One (image, world, aux) tuple per source band.
        self.assertEqual(len(out_file_list), band_count)

        image_names = sorted(image.name for image, _world, _aux in out_file_list)
        input_stem = Path(test_tif_filename).stem
        # The .zNN suffix is 0-indexed, so a 5-band raster yields .z00 .. .z04.
        expected_names = sorted(
            f'{input_stem}.z{band:02d}.png' for band in range(band_count)
        )
        self.assertEqual(image_names, expected_names)

    @patch('hybig.browse.get_target_grid_parameters')
    @patch('hybig.browse.reproject')
    def test_create_browse_imagery_source_outside_crs_area_of_use(
        self, reproject_mock, get_target_grid_parameters_mock
    ):
        """Antarctic data requested in a north polar CRS is skipped.

        No reprojection is attempted and an empty list is returned, rather
        than an exception being raised.

        """
        message = HarmonyMessage(
            {
                'format': {
                    'mime': 'image/png',
                    'crs': 'EPSG:3413',
                    'srs': {'epsg': 'EPSG:3413'},
                    'scaleExtent': {
                        'x': {'min': -4194304, 'max': 4194304},
                        'y': {'min': -4194304, 'max': 4194304},
                    },
                }
            }
        )
        mock_logger = MagicMock(spec=Logger)
        raster_data = np.ones((1, 300, 200), dtype='uint8')

        with rasterio_test_file(
            raster_data=raster_data,
            count=1,
            height=300,
            width=200,
            crs=CRS.from_string('EPSG:3031'),
            transform=Affine(1000.0, 0.0, -300000.0, 0.0, -1000.0, 600000.0),
        ) as test_tif_filename:
            out_file_list = create_browse_imagery(
                message, test_tif_filename, HarmonySource({}), None, mock_logger
            )

        self.assertListEqual(out_file_list, [])
        get_target_grid_parameters_mock.assert_not_called()
        reproject_mock.assert_not_called()
        mock_logger.warning.assert_called_once()

    def test_validate_file_crs_valid(self):
        """Valid file should return None."""
        ds = Mock(DatasetReader)
        ds.crs = CRS.from_epsg(4326)
        try:
            validate_file_crs(ds)
        except Exception:
            self.fail('Valid file threw unexpected exception.')

    def test_validate_file_crs_missing(self):
        """Invalid file should raise exception."""
        ds = Mock(DatasetReader)
        ds.crs = None
        with self.assertRaisesRegex(HyBIGError, 'Input geotiff must have defined CRS.'):
            validate_file_crs(ds)

    def test_validate_file_type_valid(self):
        """Validation should not raise exception."""
        ds = Mock(DatasetReader)
        ds.driver = 'GTiff'
        try:
            validate_file_type(ds)
        except Exception:
            self.fail('Valid file type threw unexpected exception.')

    def test_validate_file_type_invalid(self):
        """Only GTiff drivers work."""
        ds = Mock(DatasetReader)
        ds.driver = 'NetCDF4'
        with self.assertRaisesRegex(
            HyBIGError, 'Input file type not supported: NetCDF4'
        ):
            validate_file_type(ds)

    @patch('hybig.color_utility.requests.get')
    def test_palette_from_remote_colortable(self, mock_get):
        with self.subTest('successful retrieval of colortable'):
            returned_colortable = (
                'nv 0 0 0 0\n-9999 43 0 26\n273.15 45 0 28\n273.30 48 0 31'
            )
            url = 'http://colortable.org'
            mock_get.return_value.ok = True
            mock_get.return_value.text = returned_colortable

            expected_palette = ColorPalette()
            expected_palette.read_file_txt(
                lines=[
                    'nv 0 0 0 0',
                    '-9999 43 0 26',
                    '273.15 45 0 28',
                    '273.30 48 0 31',
                ]
            )

            actual_palette = palette_from_remote_colortable(url)
            self.assertEqual(expected_palette, actual_palette)

        with self.subTest('failed retrieval of colortable'):
            url = 'http://this-domain-does-not-exist.com/bad-url'
            failed_response = Response()
            failed_response.status_code = 404
            mock_get.return_value = failed_response

            with self.assertRaises(HyBIGError) as excepted:
                palette_from_remote_colortable(url)

            self.assertEqual(
                excepted.exception.message,
                (
                    'Failed to retrieve color table at'
                    ' http://this-domain-does-not-exist.com/bad-url'
                ),
            )
            self.assertIsInstance(excepted.exception.__cause__, HTTPError)

    def test_scale_paletted_1band_clips_underflow_values(self):
        """Test that values below the palette min are clipped to lowest color."""
        from hybig.browse import scale_paletted_1band

        # Create test data with values below the palette minimum
        # Palette covers 100-400, but data includes -50 and 50
        data_with_underflow = np.array(
            [
                [-50, 50, 100, 200],
                [100, 200, 300, 400],
                [50, 100, 200, 300],
                [-100, 0, 150, 250],
            ]
        ).astype('float64')
        # functional equivalent of DataArray().expand_dims("bands")
        data_with_underflow = data_with_underflow[np.newaxis, :, :]

        # Expected: underflow values (-50, 50, 0, -100) should map to index 0
        # which is the lowest color (red at value 100)
        expected_raster = np.array(
            [
                [
                    [0, 0, 0, 1],  # -50, 50 -> 0 (red), 100->0, 200->1
                    [0, 1, 2, 3],  # 100->0, 200->1, 300->2, 400->3
                    [0, 0, 1, 2],  # 50, 100 -> 0, 200->1, 300->2
                    [0, 0, 0, 1],  # -100, 0 -> 0, 150->0, 250->1
                ],
            ],
            dtype='uint8',
        )

        image_palette = convert_colormap_to_palette(self.colormap)
        actual_raster, _, _ = scale_paletted_1band(data_with_underflow, image_palette)
        assert_array_equal(expected_raster, actual_raster, strict=True)

    def test_scale_paletted_1band_clips_overflow_values(self):
        """Test that values above the palette max are clipped to highest color."""
        from hybig.browse import scale_paletted_1band

        # Create test data with values above the palette maximum
        # Palette covers 100-400, but data includes 500 and 1000
        data_with_overflow = np.array(
            [
                [100, 200, 300, 400],
                [400, 500, 600, 1000],
                [200, 300, 400, 500],
                [300, 350, 400, 800],
            ]
        ).astype('float64')
        # functional equivalent of DataArray().expand_dims("bands")
        data_with_overflow = data_with_overflow[np.newaxis, :, :]

        # Expected: overflow values (500, 600, 1000, 800) should map to index 3
        # which is the highest color (blue at value 400)
        expected_raster = np.array(
            [
                [
                    [0, 1, 2, 3],  # 100->0, 200->1, 300->2, 400->3
                    [3, 3, 3, 3],  # 400->3, 500->3, 600->3, 1000->3
                    [1, 2, 3, 3],  # 200->1, 300->2, 400->3, 500->3
                    [2, 2, 3, 3],  # 300->2, 350->2, 400->3, 800->3
                ],
            ],
            dtype='uint8',
        )

        image_palette = convert_colormap_to_palette(self.colormap)
        actual_raster, _, _ = scale_paletted_1band(data_with_overflow, image_palette)
        assert_array_equal(expected_raster, actual_raster, strict=True)

    def test_scale_paletted_1band_with_nan_and_clipping(self):
        """Test that NaN values map to nodata while clipping still works."""
        from hybig.browse import scale_paletted_1band

        # Create test data with NaN, underflow, and overflow values
        data_mixed = np.array(
            [
                [np.nan, -50, 100, 500],
                [50, 200, 300, 1000],
                [100, np.nan, 400, 600],
                [-100, 250, np.nan, 800],
            ]
        ).astype('float64')
        # functional equivalent of DataArray().expand_dims("bands")
        data_mixed = data_mixed[np.newaxis, :, :]

        # Expected: NaN -> 4 (nodata), underflow -> 0, overflow -> 3
        expected_raster = np.array(
            [
                [
                    [4, 0, 0, 3],  # NaN->4, -50->0, 100->0, 500->3
                    [0, 1, 2, 3],  # 50->0, 200->1, 300->2, 1000->3
                    [0, 4, 3, 3],  # 100->0, NaN->4, 400->3, 600->3
                    [0, 1, 4, 3],  # -100->0, 250->1, NaN->4, 800->3
                ],
            ],
            dtype='uint8',
        )

        image_palette = convert_colormap_to_palette(self.colormap)
        actual_raster, actual_palette, _ = scale_paletted_1band(
            data_mixed, image_palette
        )
        assert_array_equal(expected_raster, actual_raster, strict=True)

        # Verify nodata color is transparent
        expected_nodata_color = (0, 0, 0, 0)
        self.assertEqual(actual_palette[np.uint8(4)], expected_nodata_color)

    def test_scale_paletted_1band_full_256_color_palette(self):
        """Test that a full 256-entry palette with no nodata reserves a slot."""
        from hybig.browse import scale_paletted_1band

        # Full 256-entry palette keyed 0-255, no nodata entry.
        full_colormap = {idx: (idx, 255 - idx, 0, 255) for idx in range(256)}
        image_palette = convert_colormap_to_palette(full_colormap)

        data = np.array(
            [
                [0, 1, np.nan, 255],
                [10, 20, 30, 40],
            ]
        ).astype('float64')
        data = data[np.newaxis, :, :]

        actual_raster, actual_palette, dst_nodata = scale_paletted_1band(
            data, image_palette
        )

        # Nodata index must be the last reserved slot (255), not 0.
        self.assertEqual(dst_nodata, np.uint8(255))
        # The reserved slot is transparent.
        self.assertEqual(actual_palette[np.uint8(255)], (0, 0, 0, 0))
        # NaN maps to the reserved nodata index.
        self.assertEqual(actual_raster[0, 0, 2], 255)
        # Real values are not shifted off by one (value 0 -> index 0).
        self.assertEqual(actual_raster[0, 0, 0], 0)

    def test_scale_paletted_1band_oversized_palette(self):
        """Test a palette with more than 256 entries and no nodata."""
        from hybig.browse import scale_paletted_1band

        oversized_colormap = {idx: (idx % 256, 0, 0, 255) for idx in range(300)}
        image_palette = convert_colormap_to_palette(oversized_colormap)

        data = np.array([[0.0, np.nan], [1.0, 2.0]]).astype('float64')
        data = data[np.newaxis, :, :]

        _, actual_palette, dst_nodata = scale_paletted_1band(data, image_palette)

        self.assertEqual(dst_nodata, np.uint8(255))
        self.assertLessEqual(len(actual_palette), 256)
        self.assertEqual(actual_palette[np.uint8(255)], (0, 0, 0, 0))

    def test_scale_paletted_1band_to_rgb_clips_underflow_values(self):
        """Test RGB output clips values below palette min to lowest color."""
        from hybig.browse import scale_paletted_1band_to_rgb

        # Create test data with values below the palette minimum
        data_with_underflow = np.array(
            [
                [-50, 50, 100, 200],
                [100, 200, 300, 400],
            ]
        ).astype('float64')
        # functional equivalent of DataArray().expand_dims("bands")
        data_with_underflow = data_with_underflow[np.newaxis, :, :]

        image_palette = convert_colormap_to_palette(self.colormap)
        actual_rgb, _ = scale_paletted_1band_to_rgb(data_with_underflow, image_palette)

        # Values -50 and 50 should get red color (255, 0, 0)
        # which is the lowest color in the palette
        self.assertEqual(actual_rgb[0, 0, 0], 255)  # Red channel for -50
        self.assertEqual(actual_rgb[1, 0, 0], 0)  # Green channel for -50
        self.assertEqual(actual_rgb[2, 0, 0], 0)  # Blue channel for -50

        self.assertEqual(actual_rgb[0, 0, 1], 255)  # Red channel for 50
        self.assertEqual(actual_rgb[1, 0, 1], 0)  # Green channel for 50
        self.assertEqual(actual_rgb[2, 0, 1], 0)  # Blue channel for 50

    def test_scale_paletted_1band_to_rgb_clips_overflow_values(self):
        """Test RGB output clips values above palette max to highest color."""
        from hybig.browse import scale_paletted_1band_to_rgb

        # Create test data with values above the palette maximum
        data_with_overflow = np.array(
            [
                [400, 500, 600, 1000],
                [300, 400, 800, 1500],
            ]
        ).astype('float64')
        # functional equivalent of DataArray().expand_dims("bands")
        data_with_overflow = data_with_overflow[np.newaxis, :, :]

        image_palette = convert_colormap_to_palette(self.colormap)
        actual_rgb, _ = scale_paletted_1band_to_rgb(data_with_overflow, image_palette)

        # Values 500, 600, 1000, 800, 1500 should get blue color (0, 0, 255)
        # which is the highest color in the palette
        for col in [1, 2, 3]:  # columns 1, 2, 3 in row 0
            self.assertEqual(actual_rgb[0, 0, col], 0)  # Red channel
            self.assertEqual(actual_rgb[1, 0, col], 0)  # Green channel
            self.assertEqual(actual_rgb[2, 0, col], 255)  # Blue channel

        for col in [2, 3]:  # columns 2, 3 in row 1
            self.assertEqual(actual_rgb[0, 1, col], 0)  # Red channel
            self.assertEqual(actual_rgb[1, 1, col], 0)  # Green channel
            self.assertEqual(actual_rgb[2, 1, col], 255)  # Blue channel

    def test_scale_paletted_1band_to_rgb_with_nan_and_clipping(self):
        """Test RGB output with NaN mapped to nodata and clipping working."""
        from hybig.browse import scale_paletted_1band_to_rgb

        # Create test data with NaN, underflow, and overflow values
        data_mixed = np.array(
            [
                [np.nan, -50, 100, 500],
                [50, 200, np.nan, 1000],
            ]
        ).astype('float64')
        # functional equivalent of DataArray().expand_dims("bands")
        data_mixed = data_mixed[np.newaxis, :, :]

        image_palette = convert_colormap_to_palette(self.colormap)
        actual_rgb, _ = scale_paletted_1band_to_rgb(data_mixed, image_palette)

        # NaN should map to nodata color (0, 0, 0)
        self.assertEqual(actual_rgb[0, 0, 0], 0)  # Red for NaN at (0,0)
        self.assertEqual(actual_rgb[1, 0, 0], 0)  # Green for NaN at (0,0)
        self.assertEqual(actual_rgb[2, 0, 0], 0)  # Blue for NaN at (0,0)

        self.assertEqual(actual_rgb[0, 1, 2], 0)  # Red for NaN at (1,2)
        self.assertEqual(actual_rgb[1, 1, 2], 0)  # Green for NaN at (1,2)
        self.assertEqual(actual_rgb[2, 1, 2], 0)  # Blue for NaN at (1,2)

        # -50 and 50 should clip to red (255, 0, 0)
        self.assertEqual(actual_rgb[0, 0, 1], 255)  # Red for -50
        self.assertEqual(actual_rgb[0, 1, 0], 255)  # Red for 50

        # 500 and 1000 should clip to blue (0, 0, 255)
        self.assertEqual(actual_rgb[2, 0, 3], 255)  # Blue for 500
        self.assertEqual(actual_rgb[2, 1, 3], 255)  # Blue for 1000


class TestCreateBrowse(TestCase):
    """A class testing the create_browse function call.

    Ensure library calls the `create_browse_imagery` function the same as the
    service.

    """

    @patch('hybig.browse.create_browse_imagery')
    def test_calls_create_browse_with_correct_params(self, mock_create_browse_imagery):
        """Ensure correct harmony message is created from inputs."""
        source_tiff = '/Path/to/source.tiff'
        params = {
            'mime': 'image/png',
            'crs': {'epsg': 'EPSG:4326'},
            'scale_extent': {
                'x': {'min': -180, 'max': 180},
                'y': {'min': -90, 'max': 90},
            },
            'scale_size': {'x': 10, 'y': 10},
        }
        mock_logger = MagicMock(spec=Logger)
        mock_palette = MagicMock(spec=ColorPalette)

        create_browse(source_tiff, params, mock_palette, mock_logger)

        mock_create_browse_imagery.assert_called_once()
        call_args = mock_create_browse_imagery.call_args[0]
        self.assertIsInstance(call_args[0], HarmonyMessage)
        self.assertEqual(call_args[1], source_tiff)
        self.assertIsInstance(call_args[2], HarmonySource)
        self.assertEqual(call_args[3], mock_palette)
        self.assertEqual(call_args[4], mock_logger)

        # verify message params.
        harmony_message = call_args[0]
        harmony_format = harmony_message.format

        # HarmonyMessage.Format does not have a json representation to compare
        # to so compare the pieces individually.
        self.assertEqual(harmony_format.mime, 'image/png')
        self.assertEqual(harmony_format['crs'], {'epsg': 'EPSG:4326'})
        self.assertEqual(harmony_format['srs'], {'epsg': 'EPSG:4326'})
        self.assertEqual(
            harmony_format['scaleExtent'],
            {
                'x': {'min': -180, 'max': 180},
                'y': {'min': -90, 'max': 90},
            },
        )
        self.assertEqual(harmony_format['scaleSize'], {'x': 10, 'y': 10})
        self.assertIsNone(harmony_message['format']['height'])
        self.assertIsNone(harmony_message['format']['width'])
        self.assertIsNone(harmony_message['format']['interpolation'])

    @patch('hybig.browse.palette_from_remote_colortable')
    @patch('hybig.browse.create_browse_imagery')
    def test_calls_create_browse_with_remote_palette(
        self, mock_create_browse_imagery, mock_palette_from_remote_color_table
    ):
        """Ensure remote palette is used."""
        mock_palette = MagicMock(sepc=ColorPalette)
        mock_palette_from_remote_color_table.return_value = mock_palette
        remote_color_url = 'https://path/to/colormap.txt'
        source_tiff = '/Path/to/source.tiff'
        mock_logger = MagicMock(spec=Logger)

        # Act
        create_browse(source_tiff, {}, remote_color_url, mock_logger)

        # Assert a remote colortable was fetched.
        mock_palette_from_remote_color_table.assert_called_once_with(remote_color_url)

        mock_create_browse_imagery.assert_called_once()
        (
            call_harmony_message,
            call_source_tiff,
            call_harmony_source,
            call_color_palette,
            call_logger,
        ) = mock_create_browse_imagery.call_args[0]

        # create_browse_imagery called with the color palette returned from
        # palette_from_remote_colortable
        self.assertEqual(call_color_palette, mock_palette)

        self.assertIsInstance(call_harmony_message, HarmonyMessage)
        self.assertIsInstance(call_harmony_source, HarmonySource)
        self.assertEqual(call_source_tiff, source_tiff)
        self.assertEqual(call_logger, mock_logger)
