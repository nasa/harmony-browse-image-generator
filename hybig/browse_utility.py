"""Module containing utility functionality for browse generation."""

from harmony_service_lib.message import Message as HarmonyMessage
from rasterio.warp import Resampling

from hybig.exceptions import HyBIGValueError

# Interpolation methods accepted in a request, keyed by their normalized
# (lower case) name. Both the UMM-S InterpolationTypes enumeration and the
# equivalent GDAL resampling names are accepted.
RESAMPLING_METHODS = {
    'nearest neighbor': Resampling.nearest,
    'nearest': Resampling.nearest,
    'near': Resampling.nearest,
    'bilinear': Resampling.bilinear,
    'bicubic': Resampling.cubic,
    'cubic': Resampling.cubic,
}

# UMM-S InterpolationTypes that have no equivalent GDAL resampling method.
UNSUPPORTED_INTERPOLATIONS = {
    'distance-weighted averaging',
    'elliptical-weighted averaging',
}


def get_resampling_method(interpolation: str | None) -> Resampling:
    """Return the rasterio resampling method for a requested interpolation.

    The interpolation is matched case-insensitively against the UMM-S
    InterpolationTypes enumeration ("Nearest Neighbor", "Bilinear", "Bicubic")
    and the equivalent GDAL names ("near", "bilinear", "cubic"). Nearest
    neighbor is used when no interpolation is requested.

    Raises HyBIGValueError for interpolations HyBIG cannot perform.

    """
    if interpolation is None or interpolation.strip() == '':
        return Resampling.nearest

    normalized = ' '.join(interpolation.lower().split())

    if normalized in RESAMPLING_METHODS:
        return RESAMPLING_METHODS[normalized]

    if normalized in UNSUPPORTED_INTERPOLATIONS:
        reason = 'is not supported by HyBIG'
    else:
        reason = 'is not a recognized interpolation method'

    raise HyBIGValueError(
        f'Interpolation "{interpolation}" {reason}. Supported values are: '
        '"Nearest Neighbor", "Bilinear" and "Bicubic".'
    )


def get_harmony_message_from_params(params: dict | None) -> HarmonyMessage:
    """Constructs a harmony message from the input parms.

    We have to create a harmony message to pass to the create_browse_imagery
    function so that both the library and service calls are identical.

    """
    if params is None:
        params = {}
    mime = params.get('mime', 'image/png')
    crs = params.get('crs', None)
    scale_extent = params.get('scale_extent', None)
    scale_size = params.get('scale_size', None)
    height = params.get('height', None)
    width = params.get('width', None)
    interpolation = params.get('interpolation', None)

    return HarmonyMessage(
        {
            'format': {
                'mime': mime,
                'crs': crs,
                'srs': crs,
                'scaleExtent': scale_extent,
                'scaleSize': scale_size,
                'height': height,
                'width': width,
                'interpolation': interpolation,
            },
        }
    )
