from pathlib import Path

import click
import yaml
import pandas as pd
import numpy as np
import re
from netCDF4 import Dataset

from spindle.utils.init_logger import get_logger
from spindle.utils.data_io import load_hdr_image, save_output_image

logger = get_logger()


def validate_file_suffix(path: Path, expected_suffix: str, description: str) -> bool:
    if not path.name.endswith(expected_suffix):
        logger.error(f"{description} does not end with '{expected_suffix}': {path}")
        return False
    return True


def proc_obs(obs_data, obs_band_names, config):
    """
    Helper to extract the Sun dist and solar zenith angle from an OBS file
    
    Parameters
    ----------
    obs_data: np.ndarray
        Array containing loaded observation data from OBS file.add()
    obs_band_names: list
        Names of each band
    config: dict
        Loaded configuration file (from YAML)
        
    Returns
    -------
    solar_zenith_rad: np.ndarray
        Solar zenith in radians 
    sun_dist: np.ndarray
        Distance to Sun in AU
    """
    
    # Extract the solar zenith (in degrees) and convert to radians
    solar_zenith_angle_ind = config['L2_proc']['obs_solar_zenith_band_index']
    solar_zenith_rad = np.radians(obs_data[solar_zenith_angle_ind])
    
    # Extract the distance (in AU) from sun 
    # The data is specified as an offset, so get the offset first, then add the two to get total dist
    sun_dist_band_ind = config['L2_proc']['obs_sun_dist_band_index']
    sun_dist_offset_match = re.search(r'au-([0-9.]+)', obs_band_names[sun_dist_band_ind])
    sun_dist_offset = float(sun_dist_offset_match.group(1))
    sun_dist = obs_data[sun_dist_band_ind] + sun_dist_offset
    
    # Error check that our final numbers seem reasonable
    if not np.all(np.logical_and(0.98 < sun_dist, sun_dist < 1.02)):
        raise ValueError("Earth-Sun offset seems non-physical.")

    return solar_zenith_rad, sun_dist


def l2_proc(l1b_data, solar_spectrum, solar_zenith_rad, sun_dist, config):
    """
    Onboard Level 2 processing that is a simplified version of M3

    Parameters
    ----------
    l1b_data : netCDF4.Dataset
        Radiance data loaded from L1B file.
    solar_spectrum : np.array
        Solar irradiance.
    solar_zenith_rad : np.ndarray
        Solar zenith angle in radians
    sun_dist: np.ndarray
        Distance to Sun in AU
    config : dict
        Configuration dictionary loaded from YAML.

    Returns
    -------
    l2_image: NetCDF4 file
    """
    logger.info("Starting L2 processing...")
    
    # Reshape solar spectrum to help with broadcasting across all pixels
    solar_spec_reshaped = solar_spectrum[:, np.newaxis, np.newaxis]
    
    # Calculate L2 per M3 docs:
    # https://pds-imaging.jpl.nasa.gov/documentation/Nettles_M3_Tutorial_WorkingWithL1BData_Final.pdf
    l2o_data = l1b_data * np.pi * np.square(sun_dist) * np.cos(solar_zenith_rad) / solar_spec_reshaped
    
    # TODO: Could incorporate dask or some other chunking if memory becomes a constraint
    
    return l2o_data


@click.command()
@click.option('--l1b_fpath', type=click.Path(exists=True, path_type=Path), required=True, 
              help='Path to the L1B radiance file (must end with "_RDN.IMG")')
@click.option('--solar_irr_fpath', type=click.Path(exists=True, path_type=Path), required=True, 
              help='Path to solar irradiance file (must end with ".TAB.txt")')
@click.option('--obs_fpath', type=click.Path(exists=True, path_type=Path), required=True, 
              help='Path to observation geometry file (must end with "_OBS.IMG")')
@click.option('--config_fpath', type=click.Path(exists=True, path_type=Path), required=True, 
              help='Path to YAML configuration file')
@click.option('--output_image_fpath', type=click.Path(path_type=Path), required=True, 
              help='Output file path')
@click.option('--log_level', type=click.Choice(['DEBUG', 'INFO', 'WARNING', 'ERROR'], case_sensitive=False), default='INFO', 
              help='Set the logging level')
def cli(l1b_fpath, solar_irr_fpath, obs_fpath, config_fpath, output_image_fpath, log_level):
    """Process L1B satellite data into L2 using configuration and ancillary files."""

    logger.setLevel(log_level.upper())

    # Log any unexpected file suffixes/types but try to proceed with processing
    validate_file_suffix(l1b_fpath, "_RDN.IMG", "L1B file")
    validate_file_suffix(solar_irr_fpath, ".TAB.txt", "Solar irradiance file")
    validate_file_suffix(obs_fpath, "_OBS.IMG", "Observation file")
    #validate_file_suffix(output_image_fpath, ".hdr", "Output image file")

    try:
        with open(config_fpath, 'r') as f:
            config = yaml.safe_load(f)
    except Exception as e:
        logger.error(f"Failed to load YAML configuration: {e}")
        raise e

    ###########################################################################
    # Load files
    # Proceed even if suffixes are wrong, but they were logged
    try:
        l1b_data, l1b_band_descriptions, l1b_band_metadata = load_hdr_image(l1b_fpath)
        l1b_band_names_float = np.array([float(val) for val in l1b_band_descriptions])
    except Exception as e:
        logger.error(f"Failed to load L1B file: {e}")
        raise e

    try:
        solar_df = pd.read_csv(solar_irr_fpath, header=None, sep='\s+')
        solar_df.columns = ["wavelength", "solar_irradiance"]
        
        # Check that our L1B band wavelengths and solar spectrum wavelengths are very similar
        if not np.allclose(l1b_band_names_float, solar_df['wavelength'].to_numpy(), atol=1e-4):
            raise logger.error('Apparent misallignment in band wavelengths for the solar spectrum')
        
    except Exception as e:
        logger.error(f"Failed to load solar irradiance file: {e}")
        raise e

    try:
        obs_data, obs_band_descriptions, _ = load_hdr_image(obs_fpath)
        solar_zenith_rad, sun_dist = proc_obs(obs_data, obs_band_descriptions, config)
    except Exception as e:
        logger.error(f"Failed to load observation file: {e}")
        raise e

    ###########################################################################
    # Generate L2 proccessing
    l2o_image = l2_proc(l1b_data=l1b_data,
                        solar_spectrum=solar_df['solar_irradiance'].to_numpy(),
                        solar_zenith_rad=solar_zenith_rad,
                        sun_dist=sun_dist,
                        config=config)

    ###########################################################################
    # Save out the file
    Path(output_image_fpath).parent.mkdir(exist_ok=True)
    
    # TODO: Use CreateCopy on a GDAL dataset to copy over most of the metadata instead of creating from scratch
    save_output_image(l2o_image, output_image_fpath, l1b_band_descriptions, l1b_band_metadata)


if __name__ == '__main__':
    cli()