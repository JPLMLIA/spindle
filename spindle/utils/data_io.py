"""Helpers for loading/saving data (including ENVI HDR images)."""

from pathlib import Path

from osgeo import gdal
import yaml
import numpy as np
from PIL import Image

from spindle.utils.init_logger import get_logger

gdal.UseExceptions()
logger = get_logger()


def load_config(config_fpath):
    """
    Load configuration file.

    Parameters
    ----------
    config_fpath : str or Path
        Path to the configuration file.

    Returns
    -------
    dict
        Configuration dictionary loaded from YAML file
        
    Raises
    ------
    FileNotFoundError
        If config.yaml file is not found
    yaml.YAMLError
        If YAML file cannot be parsed
    """
    
    if not Path(config_fpath).exists():
        raise FileNotFoundError(f"Configuration file not found: {config_fpath}")
    
    try:
        with open(config_fpath, 'r') as f:
            config = yaml.safe_load(f)
        logger.debug(f"Loaded configuration from {config_fpath}")
        return config

    except yaml.YAMLError as e:
        raise yaml.YAMLError(f"Error parsing configuration file {config_fpath}: {e}")


def load_hdr_image(hdr_path, desired_bands=None, smoke_test=False):
    """
    Load an ENVI HDR image using GDAL.

    Parameters
    ----------
    hdr_path : str or Path
        Path to the HDR file
    smoke_test : bool
        If True, only load the first band for testing

    Returns
    -------
    dataset : gdal.Dataset
        Opened GDAL dataset
    band_data : list of np.ndarray
        List of band arrays
    band_names : list of str
        List of band names
    """
    logger.info(f"Loading HDR image from: {hdr_path}")

    # Open the dataset
    dataset = gdal.Open(str(hdr_path), gdal.GA_ReadOnly)
    if dataset is None:
        raise ValueError(f"Could not open HDR file: {hdr_path}")

    n_bands = dataset.RasterCount if not smoke_test else 1
    logger.info(f"Found {n_bands} band(s) in the image (smoke_test={smoke_test})")
    if desired_bands:
        logger.info(f"Desired bands passed: {desired_bands}")

    band_data = []
    band_descriptions = []
    band_metadatas = []

    for i in range(1, n_bands + 1):  # GDAL uses 1-based indexing
        band = dataset.GetRasterBand(i)

        # Get band name (or use default naming)
        band_description = band.GetDescription()
        band_metadata = band.GetMetadata()

        # Skip the band if the desired bands are defined and this isn't one of them
        if not band_description:
            band_description = band_metadata['wavelength']
        if desired_bands and band_description not in desired_bands:
            continue

        band_descriptions.append(band_description)
        band_metadatas.append(band_metadata)

        # Read band data
        data = band.ReadAsArray()

        # Get nodata value and set those points + negative values to np.nan
        nodata_value = band.GetNoDataValue()
        if nodata_value is not None:
            #data = data.astype(float)
            data[data == nodata_value] = np.nan
            data[data < 0] = np.nan

        band_data.append(data)
        logger.info(f"Loaded band {i}: {band_description}")

    return np.array(band_data), band_descriptions, band_metadatas


def load_single_channel_png(path: str) -> np.ndarray:
    """Load a single-channel 8-bit PNG and return a 2D uint8 array.

    Raises a ValueError if the image is not single-channel (mode 'L').
    """
    with Image.open(path) as im:
        if im.mode != 'L':
            raise ValueError(f"Expected 1-channel 8-bit PNG (mode 'L') at {path}, got mode '{im.mode}'")
        array = np.asarray(im)
        if array.dtype != np.uint8:
            raise ValueError(f"PNG at {path} is not uint8; got {array.dtype}")
        return array



def save_output_image(output_image, output_path, band_descriptions, band_metadata, 
                      output_format='hdr', nodata_val=None, reference_dataset=None):
    """
    Save the output image as GeoTIFF or HDR format.

    Parameters
    ----------
    output_image : np.ndarray
        3D array of shape (bands, height, width)
    output_path : str or Path
        Output file path
    output_format : str
        Output format ('geotiff' or 'hdr')
    reference_dataset : gdal.Dataset or None
        Reference dataset to extract geospatial information
    """
    n_bands, height, width = output_image.shape

    # Determine GDAL driver and file extension
    if output_format.lower() == 'geotiff':
        driver_name = 'GTiff'
        if not str(output_path).lower().endswith('.tif'):
            output_path = str(output_path) + '.tif'
    elif output_format.lower() in ['hdr', 'HDR']:
        driver_name = 'ENVI'
        if not str(output_path).lower().endswith('.img'):
            output_path = str(output_path) + '.img'
    else:
        raise ValueError(f"Unsupported output format: {output_format}")

    # Create output dataset
    driver = gdal.GetDriverByName(driver_name)
    output_dataset = driver.Create(str(output_path), xsize=width, ysize=height, bands=n_bands, eType=gdal.GDT_Float32)

    # Copy geospatial information from reference if available
    if reference_dataset:
        if reference_dataset.GetGeoTransform() is not None:
            output_dataset.SetGeoTransform(reference_dataset.GetGeoTransform())

        if reference_dataset.GetProjection():
            output_dataset.SetProjection(reference_dataset.GetProjection())

    # Write bands
    for i in range(n_bands):
        band = output_dataset.GetRasterBand(i + 1)  # GDAL uses 1-based indexing
        band.WriteArray(output_image[i, :, :])
        band.SetDescription(band_descriptions[i])
        band.SetMetadata(band_metadata[i])

        if nodata_val is not None:
            band.SetNoDataValue(nodata_val)

    # Clean up
    output_dataset = None
    logger.info(f"Saved output image to: {output_path}")
    