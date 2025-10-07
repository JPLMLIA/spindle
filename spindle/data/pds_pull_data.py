#!/usr/bin/env python3
"""
CLI tool for downloading Moon Mineralogy Mapper (M3) data from NASA's PDS.

This uses a manifest CSV (comma-delimited) listing files with columns
at least: filename, uri, download_url. Files to download are selected by
matching filename against glob patterns from config/CLI, optionally including
or excluding browse products. Files are saved under the base download dir
replicating the subdirectory structure parsed from the URI.
"""

import time
from pathlib import Path, PurePosixPath
from typing import List, Any

import click
import requests
import pandas as pd
import yaml
from tqdm import tqdm

from spindle.utils.init_logger import get_logger
from spindle.utils.data_io import load_config


def _match_any_glob(value: str, patterns: List[str]) -> bool:
    """Return True if value matches any of the glob patterns (case-sensitive)."""
    path_like = PurePosixPath(value)
    for pattern in patterns:
        if path_like.match(pattern):
            return True
    return False


def download_file(url: str, output_path: Path, max_retries: int=10,
                  chunk_size: int=8192, timeout: int=60,
                  logger: Any=None) -> bool:
    """Download a file with retry logic.
    
    Parameters
    ----------
    url : str
        URL to download from
    output_path : Path
        Local path to save file
    max_retries : int, optional
        Maximum number of retry attempts, by default 10
    chunk_size : int, optional
        Size of chunks for streaming download, by default 8192
    timeout : int, optional
        Timeout for requests in seconds, by default 60
    logger : Any, optional
        Logger instance
        
    Returns
    -------
    bool
        True if download succeeded, False otherwise
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    for attempt in range(max_retries):
        try:
            response = requests.get(url, stream=True, timeout=timeout)
            response.raise_for_status()
            
            with open(output_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=chunk_size):
                    if chunk:
                        f.write(chunk)
            
            if logger:
                logger.debug(f"Downloaded: {output_path}")
            return True
            
        except requests.exceptions.RequestException as e:
            if attempt < max_retries - 1:
                wait_time = 2 ** attempt  # Exponential backoff
                if logger:
                    logger.warning(f"Download attempt {attempt + 1} failed for {url}: {e}. "
                                 f"Retrying in {wait_time}s...")
                time.sleep(wait_time)
            else:
                if logger:
                    logger.error(f"Download failed after {max_retries} attempts for {url}: {e}")
                return False
    
    return False


def _relative_path_from_uri(uri: str) -> str:
    """Extract the path component from a PDS URI after the first ':/' strictly.

    Example:
    'atlas:pds3:ch1:chandrayaan_1:/CH1M3_0003/DATA/.../file.LBL' ->
    'CH1M3_0003/DATA/.../file.LBL'
    """
    if ':/' not in uri:
        raise ValueError(f"URI not in expected format with ':/': {uri}")
    parts = uri.split(':/', 1)
    rel = parts[1].lstrip('/')
    if not rel:
        raise ValueError(f"URI missing path component after ':/': {uri}")
    return rel


def process_manifest_for_download(df: 'pd.DataFrame', base_download_dir: Path,
                                  max_retries: int, chunk_size: int, timeout: int,
                                  error_log_path: Path, clobber: bool,
                                  logger: Any) -> tuple[int, int]:
    """Download files listed in a manifest dataframe.

    Expects columns: 'filename', 'uri', 'download_url'.
    """
    
    logger.info(f"Processing {len(df)} files for download")

    successful_downloads = 0
    failed_downloads = 0

    with open(error_log_path, 'w', encoding='utf-8') as error_file:
        error_file.write("Download Errors Log\n")
        error_file.write("==================\n\n")

        for _, row in tqdm(df.iterrows(), total=len(df), desc="Downloading files", unit="file"):
            uri = str(row['uri'])
            url = str(row['download_url'])

            rel_path = _relative_path_from_uri(uri)
            output_path = base_download_dir / rel_path

            if output_path.exists() and not clobber:
                logger.debug(f"File already exists, skipping: {output_path}")
                continue

            if download_file(url, output_path, max_retries, chunk_size, timeout, logger):
                successful_downloads += 1
            else:
                failed_downloads += 1
                error_msg = f"Failed to download: {url} -> {output_path}\n"
                error_file.write(error_msg)
                error_file.flush()

    return successful_downloads, failed_downloads


@click.command()
@click.option('--config_path', default='spindle/config.yaml',
              help='Path to configuration file')
@click.option('--manifest_csv_path', default=None,
              help='Override manifest CSV path (comma-delimited)')
@click.option('--include_glob', multiple=True,
              help='Override include filename glob(s); can specify multiple')
@click.option('--include_browse_products/--no-include_browse_products', default=None,
              help='Override include_browse from config')
@click.option('--max_retries', default=10, type=int,
              help='Maximum number of retry attempts for downloads')
@click.option('--error_log_path', default='download_errors.txt',
              help='Path to error log file')
@click.option('--log_level', default='INFO',
              type=click.Choice(['DEBUG', 'INFO', 'WARNING', 'ERROR']),
              help='Logging level')
@click.option('--clobber', is_flag=True,
              help='Overwrite existing files')
def download_m3_data(config_path: str, manifest_csv_path: str,
                    include_glob: tuple, include_browse_products: bool,
                    max_retries: int, error_log_path: str, log_level: str,
                    clobber: bool):
    """Download Moon Mineralogy Mapper (M3) data from NASA's PDS.
    
    This tool reads a manifest CSV, filters by filename globs, and downloads
    the matching files, organizing them according to their URI-derived path.
    
    Parameters
    ----------
    config_path : str
        Path to configuration file containing PDS download settings
    identifiers : tuple of str
        Override identifier patterns from config (can specify multiple)
    max_retries : int
        Maximum number of retry attempts for downloads
    error_log_path : str
        Path to error log file for tracking failed downloads
    log_level : str
        Logging verbosity level (DEBUG, INFO, WARNING, ERROR)
    clobber : bool
        If True, overwrite existing files; if False, skip existing files
    
    Notes
    -----
    Best practices for batch downloading:
    - Use appropriate retry counts (default: 10) for network resilience
    - Progress is tracked per file, not per byte, for cleaner output
    - Files are organized by their original PDS structure via FILE_PATH
    - Both data (.IMG/.HDR) and label (.LBL) files are downloaded
    - Existing files are skipped unless --clobber is used
    - Exponential backoff is used for retries to be respectful to the server
    """
    # Setup logging
    logger = get_logger()
    logger.setLevel(log_level)
    
    # Load configuration
    try:
        config = load_config(config_path)
        pds_config = config.get('pds_download', {})
    except (FileNotFoundError, yaml.YAMLError) as e:
        logger.error(f"Failed to load config from {config_path}: {e}")
        return
    
    # Get settings from config
    download_dir = pds_config.get('base_download_dir')
    manifest_path_cfg = pds_config.get('manifest_csv_path')
    include_globs_cfg = pds_config.get('include_globs', [])
    include_browse_cfg = pds_config.get('include_browse_products', False)
    chunk_size = pds_config.get('chunk_size', 8192)
    timeout = pds_config.get('timeout', 60)

    ############################################
    # Resolve overrides
    manifest_path = manifest_csv_path or manifest_path_cfg
    include_globs = list(include_glob) if include_glob else include_globs_cfg
    if include_browse_products is None:
        include_browse_val = include_browse_cfg
    else:
        include_browse_val = include_browse_products

    if not download_dir:
        logger.error("No base download directory specified in config file")
        return
    if not manifest_path:
        logger.error("No manifest_csv_path specified in config or CLI options")
        return
    if not include_globs:
        logger.error("No include_globs specified in config or CLI options")
        return
    
    ############################################
    # Setup paths
    download_path = Path(download_dir).expanduser()
    error_log_file = Path(error_log_path)
    
    logger.info("Starting M3 data download from manifest")
    logger.info(f"Download directory: {download_path}")
    logger.info(f"Manifest path: {manifest_path}")
    logger.info(f"Include globs: {include_globs}")
    logger.info(f"Include browse: {include_browse_val}")
    logger.info(f"Max retries: {max_retries}")
    logger.info(f"Clobber existing files: {clobber}")
    
    ############################################
    # Load manifest
    df = pd.read_csv(manifest_path)

    # Filter by include_browse
    if not include_browse_val:
        if 'uri' in df.columns:
            before = len(df)
            df = df[~df['uri'].astype(str).str.contains('/browse/')]
            logger.info(f"Excluded browse entries: {before - len(df)}")

    # Filter by include_globs on filename
    if 'filename' not in df.columns:
        logger.error("Manifest missing 'filename' column")
        return
    matches_mask = df['filename'].astype(str).apply(lambda v: _match_any_glob(v, include_globs))
    df = df[matches_mask]
    if df.empty:
        logger.warning("No files match the provided include_globs")
        return

    # Deduplicate by uri
    if 'uri' not in df.columns:
        logger.error("Manifest missing 'uri' column")
        return
    before_dedup = len(df)
    df = df.drop_duplicates(subset=['uri'], keep='first')
    logger.info(f"Dropped {before_dedup - len(df)} duplicate URI entries")

    ############################################
    # Download
    successful, failed = process_manifest_for_download(df, download_path,
                                                       max_retries, chunk_size, timeout,
                                                       error_log_file, clobber, logger)

    ############################################
    # Final summary
    logger.info("Download complete!")
    logger.info(f"Total successful downloads: {successful}")
    logger.info(f"Total failed downloads: {failed}")
    if failed > 0:
        logger.warning(f"Check error log for details: {error_log_file}")


if __name__ == '__main__':
    download_m3_data()