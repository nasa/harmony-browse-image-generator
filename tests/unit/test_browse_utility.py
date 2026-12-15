"""Unit tests for browse_utility module."""

from unittest import TestCase

from rasterio.warp import Resampling

from hybig.browse_utility import (
    get_harmony_message_from_params,
    get_resampling_method,
)
from hybig.exceptions import HyBIGValueError


class TestGetResamplingMethod(TestCase):
    """Test mapping requested interpolation methods to rasterio resampling."""

    def test_default_is_nearest(self):
        """No interpolation requested uses nearest neighbor."""
        for interpolation in [None, '', '  ']:
            with self.subTest(interpolation=interpolation):
                self.assertEqual(
                    get_resampling_method(interpolation), Resampling.nearest
                )

    def test_umm_s_interpolation_types(self):
        """UMM-S InterpolationTypes map to rasterio resampling methods."""
        test_args = [
            ('Nearest Neighbor', Resampling.nearest),
            ('Bilinear', Resampling.bilinear),
            ('Bicubic', Resampling.cubic),
        ]
        for interpolation, expected in test_args:
            with self.subTest(interpolation=interpolation):
                self.assertEqual(get_resampling_method(interpolation), expected)

    def test_gdal_names(self):
        """GDAL resampling names are accepted."""
        test_args = [
            ('near', Resampling.nearest),
            ('nearest', Resampling.nearest),
            ('bilinear', Resampling.bilinear),
            ('cubic', Resampling.cubic),
        ]
        for interpolation, expected in test_args:
            with self.subTest(interpolation=interpolation):
                self.assertEqual(get_resampling_method(interpolation), expected)

    def test_case_and_whitespace_insensitive(self):
        """Matching ignores case and extra whitespace."""
        test_args = [
            ('NEAREST NEIGHBOR', Resampling.nearest),
            (' nearest  neighbor ', Resampling.nearest),
            ('BiLinear', Resampling.bilinear),
            ('BICUBIC', Resampling.cubic),
        ]
        for interpolation, expected in test_args:
            with self.subTest(interpolation=interpolation):
                self.assertEqual(get_resampling_method(interpolation), expected)

    def test_unsupported_umm_s_interpolation_types(self):
        """UMM-S types without a GDAL equivalent raise a clear error."""
        for interpolation in [
            'Distance-weighted averaging',
            'Elliptical-weighted averaging',
        ]:
            with self.subTest(interpolation=interpolation):
                with self.assertRaisesRegex(
                    HyBIGValueError,
                    f'Interpolation "{interpolation}" is not supported by HyBIG',
                ):
                    get_resampling_method(interpolation)

    def test_unrecognized_interpolation(self):
        """Unknown interpolation names raise an error."""
        with self.assertRaisesRegex(
            HyBIGValueError,
            'Interpolation "sinc" is not a recognized interpolation method. '
            'Supported values are: "Nearest Neighbor", "Bilinear" and "Bicubic".',
        ):
            get_resampling_method('sinc')


class TestGetHarmonyMessageFromParams(TestCase):
    """Test building a Harmony message from library parameters."""

    def test_interpolation_is_passed_through(self):
        """The interpolation parameter is set on the message format."""
        message = get_harmony_message_from_params({'interpolation': 'Bilinear'})
        self.assertEqual(message.format.interpolation, 'Bilinear')

    def test_interpolation_defaults_to_none(self):
        """No interpolation parameter leaves the message format unset."""
        message = get_harmony_message_from_params(None)
        self.assertIsNone(message.format.interpolation)
