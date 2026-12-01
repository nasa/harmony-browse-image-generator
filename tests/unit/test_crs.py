"""Tests exercising the crs module"""

from pathlib import Path
from shutil import rmtree
from tempfile import TemporaryDirectory
from textwrap import dedent
from unittest import TestCase
from unittest.mock import Mock, patch

import rasterio
from affine import Affine
from harmony_service_lib.message import SRS
from rasterio.crs import CRS
from rasterio.io import DatasetReader
from rasterio.transform import from_origin

from hybig.crs import (
    PREFERRED_CRS,
    choose_best_crs_from_metadata,
    choose_target_crs,
    get_longitude_intervals,
    is_source_outside_crs_area_of_use,
)
from hybig.exceptions import HyBIGValueError
from tests.unit.utility import rasterio_test_file

# Test constants
WKT_EPSG_3031 = (
    'PROJCS["WGS 84 / Antarctic Polar Stereographic",'
    'GEOGCS["WGS 84",DATUM["WGS_1984",'
    'SPHEROID["WGS 84",6378137,298.257223563,'
    'AUTHORITY["EPSG","7030"]],'
    'AUTHORITY["EPSG","6326"]],'
    'PRIMEM["Greenwich",0,AUTHORITY["EPSG","8901"]],'
    'UNIT["degree",0.0174532925199433,'
    'AUTHORITY["EPSG","9122"]],AUTHORITY["EPSG","4326"]],'
    'PROJECTION["Polar_Stereographic"],'
    'PARAMETER["latitude_of_origin",-71],'
    'PARAMETER["central_meridian",0],'
    'PARAMETER["false_easting",0],'
    'PARAMETER["false_northing",0],UNIT["metre",1,AUTHORITY["EPSG","9001"]],'
    'AUTHORITY["EPSG","3031"]]'
)

# This wkt describes 3411, but when converted to CRS, DOES NOT get updated to EPSG:3413
WKT_EPSG_3411 = (
    'PROJCS["unknown",GEOGCS["unknown",'
    'DATUM["unknown",SPHEROID["unknown",6378273,298.279411123064]],'
    'PRIMEM["Greenwich",0,AUTHORITY["EPSG","8901"]],'
    'UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]]],'
    'PROJECTION["Polar_Stereographic"],'
    'PARAMETER["latitude_of_origin",70],'
    'PARAMETER["central_meridian",-45],'
    'PARAMETER["false_easting",0],'
    'PARAMETER["false_northing",0],'
    'UNIT["metre",1,AUTHORITY["EPSG","9001"]],'
    'AXIS["Easting",SOUTH],AXIS["Northing",SOUTH]]'
)

WKT_EPSG_6050 = dedent(
    """
    PROJCS["GR96 / EPSG Arctic zone 1-25",
        GEOGCS["GR96",
            DATUM["Greenland_1996",
                SPHEROID["GRS 1980",6378137,298.257222101],
                TOWGS84[0,0,0,0,0,0,0]],
            PRIMEM["Greenwich",0,
                AUTHORITY["EPSG","8901"]],
            UNIT["degree",0.0174532925199433,
                AUTHORITY["EPSG","9122"]],
            AUTHORITY["EPSG","4747"]],
        PROJECTION["Lambert_Conformal_Conic_2SP"],
        PARAMETER["latitude_of_origin",85.4371183333333],
        PARAMETER["central_meridian",-30],
        PARAMETER["standard_parallel_1",87],
        PARAMETER["standard_parallel_2",83.6666666666667],
        PARAMETER["false_easting",25500000],
        PARAMETER["false_northing",1500000],
        UNIT["metre",1,
            AUTHORITY["EPSG","9001"]],
        AXIS["Easting",EAST],
        AXIS["Northing",NORTH],
        AUTHORITY["EPSG","6050"]]
    """
)


class TestCrs(TestCase):
    """A class that tests the crs module."""

    def setUp(self):
        self.temp_dir = Path(TemporaryDirectory().name)

    def tearDown(self):
        if self.temp_dir.exists():
            rmtree(self.temp_dir)

    def test_choose_target_crs_with_epsg_from_harmony_message(self):
        """Test SRS has an epsg code."""
        expected_CRS = CRS.from_epsg(6932)
        test_srs = SRS({'epsg': 'EPSG:6932'})
        ds = Mock(DatasetReader)
        actual_CRS = choose_target_crs(test_srs, ds)
        self.assertEqual(expected_CRS, actual_CRS)

    def test_choose_target_crs_with_wkt_from_harmony_message(self):
        """Test SRS has wkt string."""
        expected_CRS = CRS.from_epsg(6050)
        test_srs = SRS({'wkt': WKT_EPSG_6050})
        ds = Mock(DatasetReader)
        actual_CRS = choose_target_crs(test_srs, ds)
        self.assertEqual(expected_CRS, actual_CRS)

    def test_choose_target_crs_with_proj4_from_harmony_message_and_empty_epsg(self):
        """Test SRS has proj4 string."""
        expected_CRS = CRS.from_epsg(5938)
        test_srs = SRS(
            {
                'proj4': (
                    '+proj=stere +lat_0=90 +lon_0=-33 +k=0.994 '
                    '+x_0=2000000 +y_0=2000000 +datum=WGS84 +units=m +no_defs +type=crs'
                ),
                'epsg': '',
            }
        )
        ds = Mock(DatasetReader)
        actual_CRS = choose_target_crs(test_srs, ds)
        self.assertEqual(expected_CRS, actual_CRS)

    def test_choose_target_crs_with_invalid_SRS_from_harmony_message(self):
        """Test SRS does not have epsg, wkt or proj4 string."""
        test_srs_is_json = SRS({'how': 'did this happen?'})
        ds = Mock(DatasetReader)
        with self.assertRaisesRegex(HyBIGValueError, 'Bad input SRS'):
            choose_target_crs(test_srs_is_json, ds)

    @patch('hybig.crs.choose_crs_from_metadata')
    def test_choose_target_harmony_message_has_crs_but_no_srs(self, mock_choose_fxn):
        """Explicitly show we do not support format.crs only.

        We do not handle the case of a format.crs without a format.srs and
        expect to try to guess the SRS from the input data.

        """
        test_srs = None
        ds = Mock(DatasetReader)

        choose_target_crs(test_srs, ds)
        mock_choose_fxn.assert_called_once_with(ds)

    def test_choose_target_crs_with_preferred_metadata_north(self):
        """Check that preferred metadata for northern projection is found."""
        expected_CRS = PREFERRED_CRS['north']
        with rasterio_test_file(
            height=448,
            width=304,
            crs=CRS.from_epsg(3413),
            transform=Affine(25000.0, 0.0, -3850000.0, 0.0, -25000.0, 5850000.0),
            dtype='uint16',
        ) as tmp_file:
            with rasterio.open(tmp_file) as rio_data_array:
                actual_CRS = choose_target_crs(None, rio_data_array)

                self.assertEqual(expected_CRS, actual_CRS)

    def test_choose_target_crs_with_preferred_metadata_south(self):
        """Check that preferred metadata for southern projection is found."""
        expected_CRS = PREFERRED_CRS['south']

        with rasterio_test_file(
            crs=WKT_EPSG_3031,
            transform=Affine.scale(500, 300),
            dtype='uint16',
        ) as tmp_file:
            with rasterio.open(tmp_file) as rio_data_array:
                actual_CRS = choose_target_crs(None, rio_data_array)

                self.assertEqual(expected_CRS, actual_CRS)

    def test_choose_target_crs_with_preferred_metadata_global(self):
        """Check that preferred metadata for global projection is found."""
        expected_CRS = PREFERRED_CRS['global']
        with rasterio_test_file(
            count=3,
            crs=CRS.from_proj4('+proj=longlat +datum=WGS84 +no_defs +type=crs'),
        ) as tmp_file:
            with rasterio.open(tmp_file) as rio_data_array:
                actual_CRS = choose_target_crs(None, rio_data_array)

                self.assertEqual(expected_CRS, actual_CRS)

    def test_choose_target_crs_with_non_preferred_metadata_north(self):
        """Check that NSIDCs 3411 as WKT is correctly tansformed to epsg:3413."""
        expected_CRS = PREFERRED_CRS['north']

        input_CRS = CRS.from_wkt(WKT_EPSG_3411)

        with rasterio_test_file(crs=input_CRS) as tmp_file:
            with rasterio.open(tmp_file) as rio_data_array:
                actual_CRS = choose_target_crs(None, rio_data_array)
                self.assertEqual(expected_CRS, actual_CRS)

    def test_choose_target_crs_from_metadata_south(self):
        """Test EASE-2 South is correctly transformed to epsg:3031."""
        expected_CRS = CRS.from_string(PREFERRED_CRS['south'])
        ease_grid_2_south = 'EPSG:6932'
        input_CRS = CRS.from_string(ease_grid_2_south)

        with rasterio_test_file(crs=input_CRS) as tmp_file:
            with rasterio.open(tmp_file) as rio_data_array:
                actual_CRS = choose_best_crs_from_metadata(rio_data_array.crs)
                self.assertEqual(expected_CRS, actual_CRS)

    def test_choose_target_crs_from_metadata_global(self):
        """Check EASE-2 Global is correctly transformed to epsg:4326."""
        expected_CRS = CRS.from_string(PREFERRED_CRS['global'])
        ease_grid_2_global = 'EPSG:6933'
        input_CRS = CRS.from_string(ease_grid_2_global)

        with rasterio_test_file(crs=input_CRS) as tmp_file:
            with rasterio.open(tmp_file) as rio_data_array:
                actual_CRS = choose_best_crs_from_metadata(rio_data_array.crs)
                self.assertEqual(expected_CRS, actual_CRS)

    def test_multiple_crs_from_metadata(self):
        """Test curated results.

        This set of tests tests EPSG codes against expected
        preferred CRS outputs.

        These epsg codes were pulled form NSDIC's metadata database and each
        one checked against the espg.io website by hand to pick the most
        appropriate preferred CRS to select.

        Each tuple is comprised of an input EPSG code, the expected preferred
        hemisphere, and part of a name to help the reviewer.

        """
        epsg_test_codes = [
            ('EPSG:3031', 'south', 'WGS 84 / Antarctic Polar Stereographic'),
            ('EPSG:3408', 'north', 'WGS 84 / NSIDC EASE-Grid 2.0 North'),
            ('EPSG:3409', 'south', 'WGS 84 / NSIDC EASE-Grid 2.0 South'),
            ('EPSG:3411', 'north', 'WGS 84 / NSIDC Sea Ice Polar Stereographic North'),
            ('EPSG:3412', 'south', 'WGS 84 / NSIDC Sea Ice Polar Stereographic South'),
            ('EPSG:3995', 'north', 'WGS 84 / Arctic Polar Stereographic'),
            ('EPSG:3413', 'north', 'WGS 84 / NSIDC Sea Ice Polar Stereographic North'),
            ('EPSG:6931', 'north', 'WGS 84 / NSIDC EASE-Grid 2.0 North'),
            ('EPSG:3976', 'south', 'WGS 84 / NSIDC Sea Ice Polar Stereographic South'),
            ('EPSG:6932', 'south', 'WGS 84 / NSIDC EASE-Grid 2.0 South'),
            ('EPSG:6933', 'global', 'WGS 84 / NSIDC EASE-Grid 2.0 Global'),
            ('EPSG:32612', 'global', 'WGS 84 / UTM zone 12N'),
            ('EPSG:4326', 'global', 'WGS 84 / DATUM["WGS_1984",SPHEROID["WGS 84"]]'),
            ('EPSG:5332', 'global', 'ITRF2008 / International_Terrestrial_Reference'),
            ('EPSG:32613', 'global', 'WGS 84 / UTM zone 13N'),
            ('EPSG:3034', 'global', 'ETRS89-extended / LCC Europe"'),
            ('EPSG:3338', 'global', 'NAD83 / Alaska Albers"'),
            ('EPSG:3410', 'global', 'WGS 84 / NSIDC EASE-Grid 2.0 Global'),
            ('EPSG:4047', 'global', 'Unspecified datum 1980 Authalic Sphere'),
            ('EPSG:4087', 'global', 'WGS 84 / World Equidistant Cylindrical'),
            ('EPSG:4269', 'global', 'NAD83,DATUM["North_American_Datum_1983"]'),
            ('EPSG:4978', 'global', 'WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84"]'),
            ('EPSG:6340', 'global', 'NAD83(2011) / UTM zone 11N"'),
            ('EPSG:6341', 'global', 'NAD83(2011) / UTM zone 12N"'),
            ('EPSG:6342', 'global', 'NAD83(2011) / UTM zone 13N"'),
            ('EPSG:26913', 'global', 'NAD83 / UTM zone 13N'),
            ('EPSG:32606', 'global', 'WGS 84 / UTM zone 6N'),
            ('EPSG:32607', 'global', 'WGS 84 / UTM zone 7N'),
            ('EPSG:32608', 'global', 'WGS 84 / UTM zone 8N'),
            ('EPSG:32610', 'global', 'WGS 84 / UTM zone 10N'),
            ('EPSG:32611', 'global', 'WGS 84 / UTM zone 11N'),
            ('EPSG:32616', 'global', 'WGS 84 / UTM zone 16N'),
            ('EPSG:32644', 'global', 'WGS 84 / UTM zone 44N'),
            ('EPSG:32645', 'global', 'WGS 84 / UTM zone 45N'),
        ]
        for epsg_code, expected, name in epsg_test_codes:
            with self.subTest(f'{epsg_code}: {name}'):
                actual_CRS = choose_best_crs_from_metadata(epsg_code)
                self.assertEqual(actual_CRS, CRS.from_string(PREFERRED_CRS[expected]))


class TestIsSourceOutsideCrsAreaOfUse(TestCase):
    """Tests for is_source_outside_crs_area_of_use."""

    north_crs = CRS.from_string(PREFERRED_CRS['north'])
    south_crs = CRS.from_string(PREFERRED_CRS['south'])
    global_crs = CRS.from_string(PREFERRED_CRS['global'])

    def assert_outside_area_of_use(self, file_options: dict, expected: dict):
        """Check the result for each target CRS against expected values."""
        with rasterio_test_file(**file_options) as tmp_file:
            with rasterio.open(tmp_file) as src_ds:
                for target_crs, expected_result in expected.items():
                    with self.subTest(target_crs=target_crs.to_string()):
                        self.assertEqual(
                            is_source_outside_crs_area_of_use(target_crs, src_ds),
                            expected_result,
                        )

    def test_antarctic_source_near_but_not_covering_pole(self):
        """Antarctic data, similar to a NISAR granule near -85°, is outside
        the area of use for a north polar CRS.

        """
        self.assert_outside_area_of_use(
            {
                'crs': self.south_crs,
                'transform': from_origin(-300000, 600000, 1000, 1000),
                'height': 300,
                'width': 200,
            },
            {self.north_crs: True, self.south_crs: False, self.global_crs: False},
        )

    def test_antarctic_source_covering_pole(self):
        """Antarctic data including the south pole is outside the area of use
        for a north polar CRS.

        """
        self.assert_outside_area_of_use(
            {
                'crs': self.south_crs,
                'transform': from_origin(-500000, 500000, 1000, 1000),
                'height': 1000,
                'width': 1000,
            },
            {self.north_crs: True, self.south_crs: False, self.global_crs: False},
        )

    def test_arctic_source(self):
        """Arctic data is outside the area of use for a south polar CRS."""
        self.assert_outside_area_of_use(
            {
                'crs': self.north_crs,
                'transform': from_origin(-500000, 500000, 1000, 1000),
                'height': 1000,
                'width': 1000,
            },
            {self.north_crs: False, self.south_crs: True, self.global_crs: False},
        )

    def test_mid_latitude_source(self):
        """Mid-latitude data is outside the area of use for both polar CRSs."""
        self.assert_outside_area_of_use(
            {
                'crs': self.global_crs,
                'transform': from_origin(-10, 40, 1, 1),
                'height': 10,
                'width': 20,
            },
            {self.north_crs: True, self.south_crs: True, self.global_crs: False},
        )

    def test_source_partially_inside_area_of_use(self):
        """Data that only partially overlaps the area of use is retained."""
        self.assert_outside_area_of_use(
            {
                'crs': self.global_crs,
                'transform': from_origin(-10, 70, 1, 1),
                'height': 20,
                'width': 20,
            },
            {self.north_crs: False, self.south_crs: True, self.global_crs: False},
        )

    def test_flipped_geotransform_source(self):
        """A south-up geotransform, with a positive y resolution, is handled."""
        self.assert_outside_area_of_use(
            {
                'crs': self.global_crs,
                'transform': Affine(1, 0, -10, 0, 1, -80),
                'height': 10,
                'width': 20,
            },
            {self.north_crs: True, self.south_crs: False, self.global_crs: False},
        )

    def test_longitude_outside_area_of_use(self):
        """Data outside the longitude range of a UTM zone is excluded."""
        utm_zone_10n = CRS.from_string('EPSG:32610')
        test_cases = [
            ('inside zone', from_origin(-125, 50, 1, 1), False),
            ('east of zone', from_origin(-10, 50, 1, 1), True),
            ('0 to 360 longitudes', from_origin(234, 50, 1, 1), False),
        ]
        for description, transform, expected_result in test_cases:
            with self.subTest(description):
                self.assert_outside_area_of_use(
                    {
                        'crs': self.global_crs,
                        'transform': transform,
                        'height': 10,
                        'width': 4,
                    },
                    {utm_zone_10n: expected_result},
                )

    def test_source_crossing_antimeridian(self):
        """Data crossing the antimeridian intersects UTM zones either side of
        it, but not those further away.

        """
        self.assert_outside_area_of_use(
            {
                'crs': self.global_crs,
                'transform': from_origin(175, 10, 1, 1),
                'height': 10,
                'width': 10,
            },
            {
                CRS.from_string('EPSG:32601'): False,
                CRS.from_string('EPSG:32660'): False,
                CRS.from_string('EPSG:32610'): True,
            },
        )

    def test_target_crs_without_epsg_code(self):
        """A target CRS with no EPSG code has no area of use to check."""
        custom_north_polar = CRS.from_proj4(
            '+proj=stere +lat_0=90 +lat_ts=60 +lon_0=-30 +datum=WGS84'
        )
        self.assert_outside_area_of_use(
            {
                'crs': self.south_crs,
                'transform': from_origin(-300000, 600000, 1000, 1000),
                'height': 300,
                'width': 200,
            },
            {custom_north_polar: False},
        )

    def test_source_in_target_crs_outside_area_of_use(self):
        """Data already in the target CRS is retained, even if it is in a
        corner of the GIBS grid that is outside the EPSG area of use.

        """
        self.assert_outside_area_of_use(
            {
                'crs': self.north_crs,
                'transform': from_origin(3800000, -3800000, 10000, 10000),
                'height': 39,
                'width': 39,
            },
            {self.north_crs: False, self.south_crs: True, self.global_crs: False},
        )

    def test_source_bounds_not_transformable(self):
        """A full-disk geostationary source has corners that are off the
        Earth, so its geographic bounds are not finite and it is retained.

        """
        geostationary_crs = CRS.from_proj4(
            '+proj=geos +h=35786023 +lon_0=-75 +sweep=x +datum=WGS84'
        )
        self.assert_outside_area_of_use(
            {
                'crs': geostationary_crs,
                'transform': from_origin(-5434894.67, 5434894.67, 10000, 10000),
                'height': 1087,
                'width': 1087,
            },
            {self.north_crs: False, self.south_crs: False, self.global_crs: False},
        )

    def test_get_longitude_intervals(self):
        """Longitude ranges are split at the antimeridian when necessary."""
        test_cases = [
            ('simple', (-10, 10), [(-10, 10)]),
            ('global', (-180, 180), [(-180, 180)]),
            ('0 to 360 global', (0, 360), [(-180, 180)]),
            ('west > east', (170, -170), [(170, 180), (-180, -170)]),
            ('beyond 180', (170, 190), [(170, 180), (-180, -170)]),
            ('0 to 360 no crossing', (234, 240), [(-126, -120)]),
        ]
        for description, (west, east), expected_intervals in test_cases:
            with self.subTest(description):
                self.assertListEqual(
                    get_longitude_intervals(west, east), expected_intervals
                )
