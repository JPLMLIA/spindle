"""
Visualization utilities: cluster-to-channel mapping and color space conversion.
"""

from typing import Optional, Tuple, Union

import numpy as np
from colour import RGB_COLOURSPACES
from colour import RGB_to_XYZ, XYZ_to_RGB
from colour import XYZ_to_Oklab, XYZ_to_Lab, Oklab_to_XYZ, Lab_to_XYZ
from sklearn.manifold import MDS
import tifffile as tiff

from spindle.utils.init_logger import get_logger

logger = get_logger()


def render_codes_to_grayscale(
    codes: np.ndarray,
    keep_mask: np.ndarray,
    hw: Tuple[int, int],
    reduce: str = "first",
    uint8_rescale_factor: Optional[float] = None,
) -> np.ndarray:
    """Render PQ codes to a grayscale uint8 image the size of the original grid.

    Parameters
    ----------
    codes : np.ndarray
        PQ codes with shape (n_kept, m), dtype uint8.
    keep_mask : np.ndarray
        Boolean mask (rows, cols), True for kept pixels.
    hw : Tuple[int, int]
        (rows, cols) of the original grid.
    reduce : str, optional
        How to reduce the m codes to a single byte per pixel.
        One of {"first", "mean", "sum_mod_256"}, by default "first".

        "mean": average across subquantizers then cast to uint8.
        "first": use the first subcode.
        "sum_mod_256": sum across subcodes modulo 256.
    uint8_rescale_factor : Optional[float], optional
        Multiply by this factor to use entire uint8 range

    Returns
    -------
    np.ndarray
        Grayscale image (rows, cols), dtype uint8.

    Notes
    -----
    - This is a visualization convenience; it collapses m subcodes to 1 byte.
    """

    rows, cols = hw
    out = np.zeros((rows, cols), dtype=np.uint8)

    if codes.size == 0:
        return out

    logger.warning("More than 1 subvector; this may result in odd visualization results. Using %s method to reduce.", reduce)
    if reduce == "first":
        vals = codes[:, 0]
    elif reduce == "mean":
        vals = codes.mean(axis=1).astype(np.uint8)
    elif reduce == "sum_mod_256":
        vals = np.mod(codes.sum(axis=1), 256).astype(np.uint8)
    else:
        raise ValueError(f"Unknown reduce method: {reduce}")

    if uint8_rescale_factor:
        vals *= uint8_rescale_factor

    out.ravel()[np.flatnonzero(keep_mask.ravel())] = vals

    return out


def _min_max_normalize(values: np.ndarray) -> np.ndarray:
    """Normalize a 1D array to [0, 1] with a stable constant case.

    If all values are (nearly) equal, returns 0.5 for each entry to avoid
    collapsing to 0 and to give a visually mid-tone default.
    """
    # Convert to float and compute finite min/max
    v = np.asarray(values, dtype=np.float32)
    v_min = np.nanmin(v)
    v_max = np.nanmax(v)

    if not np.isfinite(v_min) or not np.isfinite(v_max):
        # Degenerate input: return zeros to avoid NaNs
        logger.error("Degenerate input in min/max normalization: returning zeros")
        return np.zeros_like(v, dtype=np.float32)

    if np.isclose(v_max, v_min):
        # Constant vector: place in the middle of [0, 1] for neutral mapping
        logger.error("Normalization factor close to zero: returning image of 0.5")
        return np.full_like(v, 0.5, dtype=np.float32)

    # Standard min-max scaling to [0, 1]
    return (v - v_min) / (v_max - v_min)


def map_centroids_to_channel_values(
    centroids: np.ndarray,
    method: str = "mds",
    channel_min: int = 32,
    channel_max: int = 255,
    distance: str = "euclidean",
    random_state: Optional[int] = 0,
    return_embedding: bool = False,
    mds_metric: bool = True,
    mds_max_iter: int = 300,
    mds_n_init: int = 4,
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """Map N-D centroids to 8-bit channel values via a 1D neighbor-preserving mapping.

    Current methods: "mds" (default), "pca".

    Parameters
    ----------
    centroids : np.ndarray
        Array of shape (k, d), cluster centroids in feature space.
    method : str, optional
        "mds" for 1D MDS, "pca" for first principal component.
    channel_min, channel_max : int, optional
        Output 8-bit range to map into.
    equalize : {None, "by_clusters", "by_pixels"}, optional
        Optional monotone equalization along the 1D order.
    weights : Optional[np.ndarray], optional
        Required when equalize="by_pixels"; weights per centroid (e.g., pixel counts).
    distance : str, optional
        Currently only "euclidean" is supported for MDS.
    random_state : Optional[int], optional
        Random seed for MDS where applicable.
    orient_with_pca : bool, optional
        If True, orient the 1D embedding so that it correlates positively with PC1.
    return_embedding : bool, optional
        If True, also return the normalized 1D embedding q in [0, 1].
    mds_metric : bool, optional
        Whether to use metric MDS. Non-metric can be more robust to nonlinearities.
    mds_max_iter : int, optional
        Max iterations for MDS optimization.
    mds_n_init : int, optional
        Number of initializations for MDS; best stress is kept.

    Returns
    -------
    np.ndarray or (np.ndarray, np.ndarray)
        channel_values : (k,) uint8 array of mapped values.
        q (optional)    : (k,) float array in [0, 1] of 1D coordinates.
    """
    centroids = np.asarray(centroids, dtype=np.float32)
    if centroids.ndim != 2 or centroids.shape[0] == 0:
        raise ValueError("centroids must be a (k, d) array with k > 0")
    if not (0 <= channel_min < channel_max <= 255):
        raise ValueError("channel_min/max must satisfy 0 <= min < max <= 255")

    # TODO: need to add support for cosine distance
    if method.lower() == "mds":
        if distance.lower() != "euclidean":
            raise NotImplementedError("Only Euclidean distance is supported for MDS currently")

        mds = MDS(n_components=1,
                  metric=mds_metric,
                  max_iter=mds_max_iter,
                  n_init=mds_n_init,
                  random_state=random_state,
                  dissimilarity="euclidean",
                  normalized_stress=False)
        embed = mds.fit_transform(centroids).reshape(-1)
    else:
        raise ValueError(f"Unknown method: {method}")

    #############################
    q = _min_max_normalize(embed)

    # Map to 8-bit channel range
    channel_values = channel_min + q * (channel_max - channel_min)
    channel_values = np.clip(np.rint(channel_values), 0, 255).astype(np.uint8)

    if return_embedding:
        return channel_values, q
    return channel_values


def float_image_to_uint8(
    img: np.ndarray,
    from_space: Optional[str] = None,
    target_rgb_space: str = "sRGB",
    clip_gamut: bool = True,
) -> np.ndarray:
    """Convert a float image to uint8, with optional perceptual->sRGB conversion.

    Parameters
    ----------
    img : np.ndarray
        Input image. If `from_space` is None, values are assumed already in [0, 255].
        If `from_space` is a perceptual space ("Oklab" or "CIELab"), `img` is
        interpreted in that space and converted to the given `target_rgb_space`.
    from_space : Optional[str]
        If provided, one of {"Oklab", "CIELab"}. When given, performs
        from_space -> XYZ -> target RGB conversion before quantizing to 8-bit.
    target_rgb_space : str
        RGB colourspace name from `colour.RGB_COLOURSPACES` to convert into.
    clip_gamut : bool
        If True, clip resulting RGB values to [0, 1] before 8-bit quantization.

    Returns
    -------
    np.ndarray
        uint8 image in RGB (if `from_space` provided) or same channel structure as
        input when `from_space` is None.
    """
    if from_space is None:
        arr = np.asarray(img, dtype=np.float32)
        arr = np.clip(arr, 0.0, 255.0)
        return np.rint(arr).astype(np.uint8)

    key = from_space.strip().lower()
    arr = np.asarray(img, dtype=np.float32)
    if arr.shape[-1] != 3:
        raise ValueError("from_space conversion requires last dimension size 3")

    # Convert perceptual -> XYZ
    if key == "oklab":
        XYZ = Oklab_to_XYZ(arr)
    elif key == "cielab":
        cs = RGB_COLOURSPACES[target_rgb_space]
        XYZ = Lab_to_XYZ(arr, illuminant=cs.whitepoint)
    else:
        raise ValueError(f"Unknown from_space: {from_space}")

    # XYZ -> RGB in the target colourspace
    cs = RGB_COLOURSPACES[target_rgb_space]
    rgb = XYZ_to_RGB(XYZ, cs)
    if clip_gamut:
        rgb = np.clip(rgb, 0.0, 1.0)
    return np.rint(np.clip(rgb * 255.0, 0.0, 255.0)).astype(np.uint8)


# TODO: Below function need more exploration
# Simply going from RGB to perceptual space doesn't change appearance
# Likely need to map to the new space and then tweak other parameters re: lighting, gamma, etc.
'''
def rgb_to_perceptual(
    rgb: np.ndarray,
    target_space: str = "Oklab",
    source_rgb_space: str = "sRGB",
) -> np.ndarray:
    """Convert an RGB image/array to a perceptual color space using `colour`.

    Parameters
    ----------
    rgb : np.ndarray
        Array shaped (..., 3). Accepts uint8 [0, 255] or float in [0, 1] or [0, 255].
    target_space : str, optional
        Target color space. Supported: "Oklab" (default), "CIELab", "Jzazbz".
    source_rgb_space : str, optional
        RGB colourspace name as defined in `colour.RGB_COLOURSPACES`, e.g.,
        "sRGB", "ACEScg", "ITU-R BT.2020".

    Returns
    -------
    np.ndarray
        Array in the target color space, same shape as input.

    Notes
    -----
    - Requires the `colour-science` package (`import colour`).
    - Values are returned in the native ranges of the target space (typically float).
    """
    if rgb.shape[-1] != 3:
        raise ValueError("rgb input must have a last dimension of size 3")

    # Convert to float in [0, 1]
    rgb = np.asarray(rgb)
    if np.issubdtype(rgb.dtype, np.integer):
        rgb_float = rgb.astype(np.float32) / 255.0
    else:
        rgb_float = rgb.astype(np.float32)
        # Heuristic: if max > 1, assume [0, 255]
        if np.nanmax(rgb_float) > 1.0:
            rgb_float = rgb_float / 255.0
    rgb_float = np.clip(rgb_float, 0.0, 1.0)

    # Resolve the source RGB colourspace
    cs = RGB_COLOURSPACES[source_rgb_space]

    # Convert RGB -> XYZ (with gamma decoding via colour's colourspace definition)
    # The signature applies the decoding by default in recent versions of colour.
    XYZ = RGB_to_XYZ(rgb_float, cs)

    # Dispatch to target space
    key = target_space.strip().lower()
    if key == "oklab":
        return XYZ_to_Oklab(XYZ)
    # Default to CIELab when not Oklab.
    if key == "cielab":
        # Use the RGB colourspace whitepoint for Lab conversion
        return XYZ_to_Lab(XYZ, illuminant=cs.whitepoint)
    return XYZ_to_Lab(XYZ, illuminant=cs.whitepoint)


def save_cielab_tiff(
    lab: np.ndarray,
    path: str,
    dtype: str = "float32",
    compress: str = "deflate",
    bigtiff: bool = False,
    description: Optional[str] = None,
) -> None:
    """Save a CIELab array as a TIFF using float32 by default.

    Notes
    -----
    - This writes the raw Lab channels to TIFF. Many viewers may not
      auto-interpret Lab without specific tags; for broad compatibility,
      keep the `.npy` for analysis and use sRGB PNGs for display.
    - If you need strict Lab photometric tags, additional TIFF tags must
      be set; tifffile support varies by viewer.
    """
    if lab.shape[-1] != 3:
        raise ValueError("CIELab array must have last dimension size 3")
    if dtype not in ("float32",):
        raise ValueError("Only float32 output is supported currently for Lab TIFF")

    data = lab.astype(np.float32, copy=False)
    metadata = {}
    if description:
        metadata["description"] = description

    tiff.imwrite(
        path,
        data,
        bigtiff=bigtiff,
        compression=compress,
        metadata=metadata or None,
    )
'''