# Changelog

HyBIG follows semantic versioning. All notable changes to this project will be
documented in this file. The format is based on [Keep a
Changelog](http://keepachangelog.com/en/1.0.0/).

## [v2.10.0] - 2026-12-14

### Added

* Support for the `interpolation` request parameter. In addition to the default nearest neighbor resampling, browse imagery can now be produced using `Bilinear` or `Bicubic` interpolation, matching the UMM-S `InterpolationTypes` enumeration. The equivalent GDAL names (`near`, `bilinear`, `cubic`) are also accepted. Single-band data is interpolated before the color palette is applied, so paletted outputs remain GIBS compatible. The `Distance-weighted averaging` and `Elliptical-weighted averaging` methods are not supported, and requests for them fail validation without retries.

## [v2.9.5] - 2026-12-02

### Changed

* Raise Harmony NoRetryException in the adapter code if an uncaught error is deterministic. This allows Harmony's default 5 retries to be skipped if we know the error won't resolve itself. Only network failures for requests made directly by HyBIG, such as retrieving a remote color palette, will still raise a HyBIGServiceError (HarmonyException), as downloads and staging are already retried by harmony-service-lib.

### Fixed

* [GITC-9875](https://bugs.earthdata.nasa.gov/browse/GITC-9875): Skip reprojecting data that lies entirely outside the latitude range of the GIBS polar grid for the target CRS (north or south of ~38.8 degrees latitude). For example, avoids processing south pole data if the output CRS is North Polar Stereographic.

## [v2.9.4] - 2026-11-18

* Updated readme with documentation about the behavior of multi-banded inputs to HyBIG.

### Fixed

* [#85](https://github.com/nasa/harmony-browse-image-generator/issues/85): When a variable is requested, HyBIG now selects the STAC asset whose file name ends with that variable name (e.g., `..._LST.tif` for `LST`), instead of always using the first asset with a 'visual' or 'data' role. Collections that store one GeoTIFF per variable (e.g., ECOSTRESS, OPERA DSWx) previously produced browse imagery of the wrong variable. If no asset matches, the previous behavior is used.

## [v2.9.3] - 2026-10-26

### Changed

* Updated pyproject.toml to fix a build issue since the previous version did not build the module.

### Removed

* Removed Pillow, matplotlib and GDAL dependencies due to multiple CVEs, replaced with vendored ColorPalette etc. functions.

## [v2.9.2] - 2026-10-26

### Removed

* Removed Pillow, matplotlib and GDAL dependencies due to multiple CVEs, replaced with vendored ColorPalette etc. functions.


## [v2.9.1] - 2026-10-12

### Fixed

* [GITC-9678](https://bugs.earthdata.nasa.gov/browse/GITC-9678): Fixed a bug where a single-band GeoTIFF with an embedded color map but no nodata value raised `HyBIGError: None`. The embedded palette is now used even when its nodata entry is absent or unmapped, mapped nodata values (including zero) are preserved, and PNG output reserves a transparent palette entry in these cases.


## [v2.9.0] - 2026-09-11

### Changed

* [GITC-9345](https://bugs.earthdata.nasa.gov/browse/GITC-9345): Added support for inputs with greater than 4 bands. High-dimensional input data will be split into a separate browse image per band and given the `zNN` suffix. Additionally, two-banded inputs will now be treated as RGB instead of resulting in a service error.


## [v2.8.2] - 2026-07-30

* Added multithreading to gdalwarp call to improve performance.


## [v2.8.1] - 2026-07-28

* [GITC-9248](https://bugs.earthdata.nasa.gov/browse/GITC-9248): Reduced number of output tiles from HyBIG service through a number of optimizations.
* Minor performance optimizations for large jobs


## [v2.8.0] - 2026-07-17

* [GITC-9047](https://bugs.earthdata.nasa.gov/browse/GITC-9047): Updated adapter code to now log a message when a request produces no data, but not throw a service error. Previously, jobs with no output would produce this error: `WorkItem failed: nasa/harmony-browse-image-generator:2.7.0: list index out of range`
* [GITC-9048](https://bugs.earthdata.nasa.gov/browse/GITC-9048): Fixed a bug where some granules fail to process due to an inverted latitude coordinate system.
* [GITC-9148](https://bugs.earthdata.nasa.gov/browse/GITC-9148): Removed an "optimization" when reading from the source data that caused an unintended bug when reprojecting some types of data from EPSG:4326 to EPSG:3413. The consequence of removing this code is that requests for downsampled browse images will use more memory, but this is not a common mode for HyBIG.
* Update harmony-service-lib to 3.0 and pillow to 12.3.0


## [v2.7.0] - 2026-05-11

### Changed

* [GITC-8962](https://bugs.earthdata.nasa.gov/browse/GITC-8962): Memory and performance optimization for reading data from source when width and height or scale size parameters are not the full resolution of the data.
* [GITC-9016](https://bugs.earthdata.nasa.gov/browse/GITC-9016): Skip outputting tiles that contain all-NaN pixels as a bug fix and performance optimization.

## [v2.6.2] - 2026-04-14

### Changed

* Update Pillow to version 12.2.0

## [v2.6.1] - 2026-01-14

### Changed

* Bugfix for v2.6.0 to fix regression test failure.

## [v2.6.0] - 2026-01-14

### Changed

* Refactored code be more memory efficient, reducing peak memory usage when processing large granules by about 90% at no performance hit. This is accomplished by fundamentally changing the way data is read, doing away with rioxarray and instead using rasterio directly. The DatasetReader allows for windowed reads into the source data, at the expense of having to reimplement the mask_and_scale functionality that is provided by rioxarray.
* Minor changes related to resolving tech debt and code quality improvements throughout.

## [v2.5.1] - 2026-01-06

### Changed

* GitHub release notes for HyBIG will now include the commit history for that
  release.

* Service libraries updated to address vulnerabilities.

## [v2.5.0] - 2026-12-03

### Changed

* Correctly handle clipping behavior for values outside the colormap range

## [v2.4.2] - 2025-10-28

### Changed

* Dynamically determine nodata index based on where it is supplied in the remote/embedded color table for a product.

## [v2.4.1] - 2025-06-23

### Changed

* Fix bug with JPEG driver on single-banded input granules. Since we are now palettizing where possible since 2.4.0, this creates an issue when trying to output in JPEG since color palettes (and transparency) are not supported.


## [v2.4.0] - 2025-04-28

### Changed

* Fix rasterization issues with palettized granules. Source images now retain their palette in a scaled form, rather than reinterpreting the palette. [[#50](https://github.com/nasa/harmony-browse-image-generator/pull/50)]
* Minor bugfixes and type formatting improvements.

## [v2.3.0] - 2025-02-26

### Changed

* Fix images that cross the antimeridian. Target extents are corrected when the bounding box crosses the dateline. [[#48](https://github.com/nasa/harmony-browse-image-generator/pull/48)]

## [v2.2.0] - 2024-12-19

### Changed

* NODATA and TRANSPARENT values are merged. [[#41](https://github.com/nasa/harmony-browse-image-generator/pull/41)]
  - User visible change: paletted PNG output images will have up to 254 color
    values and a 255th value that is transparent.
  - Internal code changes: removes `TRANSPARENT_IDX` (254) and uses
    `NODATA_IDX` (255) in its stead.  A color of (0,0,0,0) was previously set to
    both the indexes (254 and 255) in the output PNGs and now only 255 will have
    this value. This change ensures the round-trip from single band to RGBA to
    Paletted PNG is consistent.

## [v2.1.0] - 2024-12-13

### Changed

* Input GeoTIFF RGB[A] images are **no longer palettized** when converted to a PNG. The new resulting output browse images are now 3 or 4 band PNG retaining the color information of the input image.[[#39](https://github.com/nasa/harmony-browse-image-generator/pull/39)]
* Changed pre-commit configuration to remove `black-jupyter` dependency [[#38](https://github.com/nasa/harmony-browse-image-generator/pull/38)]
* Updates service image's python to 3.12 [[#38](https://github.com/nasa/harmony-browse-image-generator/pull/38)]
* Simplifies test scripts to run with pytest and pytest plugins [[#38](https://github.com/nasa/harmony-browse-image-generator/pull/38)]

### Removed

* Removes `test_code_format.py` in favor of `ruff` pre-commit configuration [[#38](https://github.com/nasa/harmony-browse-image-generator/pull/38)]


## [v2.0.2] - 2024-10-15

### Fixed

**DAS-2259**
- Corrects bug with RGBA input tifs.

## [v2.0.1] - 2024-10-06

### Changed

* Updates service image to be built on AMD64.
* Updates internal libraries


## [v2.0.0] - 2024-07-19

**DAS-2180** - Adds pip installable library.

This release is a refactor that extracts browse image generation logic from the
harmony service code. There are no user visible changes to the existing
functionality.  The new library,
[hybig-py](https://pypi.org/project/hybig-py/), provides the `create_browse`
function to generate browse images, see the README.md for details.

## [v1.2.2] - 2024-06-18

### Changed
Removes internal dependency on conda.

## [v1.2.1] - 2024-06-10

### Changed
Updated internal library dependencies.

## [v1.2.0] - 2024-05-28

### Added
Adds functionality to retrieve '`visual`' asset for multi-file
granules. Harmony creates this type of asset when the UMM-G is correctly
configured with a "BROWSE IMAGE SOURCE" subtype.

## [v1.1.0] - 2024-04-30

### Changed
Changes the computation for an output image's default scale extent. Previously
we considered ICD preferred ScaleExtents as covering the entire globe or pole.
This change now takes just the input image bounds and converts them to the target crs
and uses that transformed boundry as the default region to make a scale extent from.

Upgraded harmony-service-lib to v1.0.26

## [v1.0.2] - 2024-04-05

This version of HyBIG correctly handles missing/bad input data marked by _FillValue or NoData.
Anytime a bad value occurs in the input raster, the output png image will set to transparent.

## [v1.0.1] - 2024-04-05

This version of HyBIG updates the repository to use `black` code formatting
throughout. There should be no functional change to the service.

## [v1.0.0] - 2024-01-22
This version of the Harmony Browse Image Generator (HyBIG) contains all
functionality previously released internally to EOSDIS as
sds/harmony-browse-image-generator:0.0.11.

Additional contents to the repository include updated documentation and files
outlined by the NASA open-source guidelines.

For more information on internal releases prior to NASA open-source approval,
see legacy-CHANGELOG.md.

[unreleased]: https://github.com/nasa/harmony-browse-image-generator/
[v2.10.0]: https://github.com/nasa/harmony-browse-image-generator/releases/tag/2.10.0
[v2.9.5]: https://github.com/nasa/harmony-browse-image-generator/releases/tag/2.9.5
[v2.9.4]: https://github.com/nasa/harmony-browse-image-generator/releases/tag/2.9.4
[v2.9.3]: https://github.com/nasa/harmony-browse-image-generator/releases/tag/2.9.3
[v2.9.2]: https://github.com/nasa/harmony-browse-image-generator/releases/tag/2.9.2
[v2.9.1]: https://github.com/nasa/harmony-browse-image-generator/releases/tag/2.9.1
[v2.9.0]: https://github.com/nasa/harmony-browse-image-generator/releases/tag/2.9.0
[v2.8.2]: https://github.com/nasa/harmony-browse-image-generator/releases/tag/2.8.2
[v2.8.1]: https://github.com/nasa/harmony-browse-image-generator/releases/tag/2.8.1
[v2.8.0]: https://github.com/nasa/harmony-browse-image-generator/releases/tag/2.8.0
[v2.7.0]: https://github.com/nasa/harmony-browse-image-generator/releases/tag/2.7.0
[v2.6.2]: https://github.com/nasa/harmony-browse-image-generator/releases/tag/2.6.2
[v2.6.1]: https://github.com/nasa/harmony-browse-image-generator/releases/tag/2.6.1
[v2.6.0]: https://github.com/nasa/harmony-browse-image-generator/releases/tag/2.6.0
[v2.5.1]: https://github.com/nasa/harmony-browse-image-generator/releases/tag/2.5.1
[v2.5.0]: https://github.com/nasa/harmony-browse-image-generator/releases/tag/2.5.0
[v2.4.2]: https://github.com/nasa/harmony-browse-image-generator/releases/tag/2.4.2
[v2.4.1]: https://github.com/nasa/harmony-browse-image-generator/releases/tag/2.4.1
[v2.4.0]: https://github.com/nasa/harmony-browse-image-generator/releases/tag/2.4.0
[v2.3.0]: https://github.com/nasa/harmony-browse-image-generator/releases/tag/2.3.0
[v2.2.0]: https://github.com/nasa/harmony-browse-image-generator/releases/tag/2.2.0
[v2.1.0]: https://github.com/nasa/harmony-browse-image-generator/releases/tag/2.1.0
[v2.0.2]: https://github.com/nasa/harmony-browse-image-generator/releases/tag/2.0.2
[v2.0.1]: https://github.com/nasa/harmony-browse-image-generator/releases/tag/2.0.1
[v2.0.0]: https://github.com/nasa/harmony-browse-image-generator/releases/tag/2.0.0
[v1.2.2]: https://github.com/nasa/harmony-browse-image-generator/releases/tag/1.2.2
[v1.2.1]: https://github.com/nasa/harmony-browse-image-generator/releases/tag/1.2.1
[v1.2.0]: https://github.com/nasa/harmony-browse-image-generator/releases/tag/1.2.0
[v1.1.0]: https://github.com/nasa/harmony-browse-image-generator/releases/tag/1.1.0
[v1.0.2]: https://github.com/nasa/harmony-browse-image-generator/releases/tag/1.0.2
[v1.0.1]: https://github.com/nasa/harmony-browse-image-generator/releases/tag/1.0.1
[v1.0.0]: https://github.com/nasa/harmony-browse-image-generator/releases/tag/1.0.0
