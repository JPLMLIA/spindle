"""
Collection of core data processing/quantization utilities.
"""

import numpy as np

import faiss

from spindle.utils.init_logger import get_logger

logger = get_logger()


def compute_low_value_mask_and_clip(data_bands_first, threshold=1e-3):
    """Clip negatives, then compute a low-value mask across pixels.

    Parameters
    ----------
    data_bands_first : np.ndarray
        Input array in bands-first layout: (bands, rows, cols), dtype float-like.
    threshold : float, optional
        Mean-per-pixel threshold (across bands) below which pixels are masked,
        by default 1e-3.

    Returns
    -------
    mask : np.ndarray
        Boolean mask of shape (rows, cols) where True indicates pixels to keep
        (mean >= threshold).
    clipped : np.ndarray
        Clipped array (negatives set to 0) with same shape as input.

    Notes
    -----
    - Negatives are set to zero in the entire cube before masking.
    - The mean is computed over the bands axis (axis=0 for bands-first).
    """
    assert data_bands_first.ndim == 3, "Expected (bands, rows, cols)"

    # Clip negatives to 0
    clipped = np.clip(data_bands_first, 0, None)

    # Mean over bands (axis=0) -> (rows, cols)
    per_pixel_mean = clipped.mean(axis=0)
    mask = per_pixel_mean >= threshold

    return mask, clipped


def average_spectral_bands(bands_first_image, n_bands_to_average) -> np.ndarray:
    """
    Averages a 3D image across a specified number of bands.

    This function requires the total number of bands to be perfectly
    divisible by `n`.

    Args:
        bands_first_image (np.ndarray)
            The input 3D image with shape (bands, height, width).
        n_bands_to_average (int)
            The number of consecutive bands to average together.

    Returns:
        np.ndarray
            The resulting 3D image with averaged bands. Its shape will be (bands/n, height, width).
    
    Raises:
        ValueError: If the number of bands is not divisible by `n`.
    """
    
    # Get the original dimensions
    bands, height, width = bands_first_image.shape

    # Calculate how many full groups of n bands exist
    num_full_groups = bands // n_bands_to_average
    
    # Slice the array into the part that is divisible and the remainder
    divisible_part = bands_first_image[:num_full_groups * n_bands_to_average]
    remainder_part = bands_first_image[num_full_groups * n_bands_to_average:]
    
    output_parts = []
    
    # Process the main, divisible part of the image
    if num_full_groups > 0:
        averaged_divisible = divisible_part.reshape(num_full_groups, n_bands_to_average, height, width).mean(axis=1)
        output_parts.append(averaged_divisible)

    # Process the remainder if it exists
    if remainder_part.shape[0] > 0:
        # Average the remaining bands, keeping the dimension for concatenation
        averaged_remainder = remainder_part.mean(axis=0, keepdims=True)
        output_parts.append(averaged_remainder)
    
    # Combine the processed parts
    if not output_parts:
        return np.array([]).reshape((0, height, width))
        
    return np.concatenate(output_parts, axis=0)


def extract_good_pixels_as_matrix(clipped_bands_first, good_mask, out_type=np.float32):
    """Extract pixels that are valid and reshape to a 2D matrix [n_kept, d].

    Parameters
    ----------
    clipped_bands_first : np.ndarray
        Clipped data, shape (bands, rows, cols).
    good_mask : np.ndarray
        Boolean mask of shape (rows, cols) where True means keep.

    Returns
    -------
    X : np.ndarray
        2D array of kept pixel spectra, shape (n_kept, d) with d=bands.
    hw : Tuple[int, int]
        The (rows, cols) of the original grid.

    Notes
    -----
    - Pixels not in `keep_mask` are excluded entirely.

    """
    bands, rows, cols = clipped_bands_first.shape
    good_pixel_inds = np.flatnonzero(good_mask.ravel())

    # For bands-first, we take each band's plane and index kept pixels
    stacked_pixels = clipped_bands_first.reshape(bands, rows * cols)[:, good_pixel_inds].T  # (n_kept, bands)

    return stacked_pixels.astype(out_type, copy=False), (rows, cols)


def pad_features_to_multiple(X, m):
    """Pad feature dimension with zeros so that d % m == 0. This is useful for 
    FAISS PQ indexing which requires that the dimension `d` is divisible by `m`

    Parameters
    ----------
    X : np.ndarray
        2D data matrix, shape (n, d).
    m : int
        Number of subquantizers for PQ; target multiple for d.

    Returns
    -------
    X_pad : np.ndarray
        Possibly padded matrix with shape (n, d_pad).
    pad : int
        Number of zero features appended (0 if already divisible).

    Notes
    -----
    - .
    """
    n, d = X.shape
    remainder = d % m

    if remainder == 0:
        return X, 0

    pad = m - remainder
    logger.warning("Padding feature dimension from d=%d to d_pad=%d to satisfy d %% m == 0", 
                   d, d + pad)
    X_pad = np.pad(X, ((0, 0), (0, pad)), mode="constant", constant_values=0.0)

    return X_pad, pad


# XXX: Likely don't want to use this quantization method. PQ is more flexible for defining number of bits desired
def build_scalar_index_and_get_codes(data, faiss_dtype=faiss.ScalarQuantizer.QT_8bit_uniform, metric=faiss.METRIC_INNER_PRODUCT):
    """Build a 4-bit ScalarQuantizer FAISS index (train + add).
    
    Parameters
    ----------
    X : np.ndarray
        L2-normalized data matrix of shape (n, d), dtype float32.
    metric : int, optional
        FAISS metric (e.g., faiss.METRIC_INNER_PRODUCT), by default IP.

    Returns
    -------
    faiss.Index
        Trained and populated IndexScalarQuantizer.

    Notes
    -----
    - Uses `QT_4bit` to quantize each scalar into 16 levels.

    """
    n, d = data.shape

    index = faiss.IndexScalarQuantizer(d, faiss_dtype, metric)

    # Some SQ variants require training; calling it is safe even if not needed.
    index.train(data)
    index.add(data)

    # Compute per-vector codes
    codes = index.sq.compute_codes(data)

    return index, codes


def build_pq_index_and_get_codes(data, m=16, n_bits=8, metric=faiss.METRIC_INNER_PRODUCT):
    """Build a PQ index and compute per-vector PQ codes (uint8).

    Parameters
    ----------
    data: np.ndarray
        L2-normalized data matrix of shape (n, d_pad), dtype float32.
        (Already padded so that d_pad % m == 0.)
    m : int, optional
        Number of subquantizers, by default 16.
    n_bits : int, optional
        Bits per subquantizer (e.g., 2, 4, or 8), by default 8.
    metric : int, optional
        FAISS metric (e.g., METRIC_INNER_PRODUCT), by default IP.

    Returns
    -------
    index : faiss.Index
        Trained and populated IndexPQ.
    codes : np.ndarray
        PQ codes of shape (n, m), dtype uint8.

    Notes
    -----
    - Trains PQ on X, adds X to the index, and computes codes via the
      ProductQuantizer (`index.pq.compute_codes(X)`).
    """
    n, d_pad = data.shape

    assert d_pad % m == 0, "X must be padded so that d % m == 0 before calling PQ"

    index = faiss.IndexPQ(d_pad, m, n_bits, metric)
    index.train(data)
    index.add(data)

    # Compute per-vector PQ codes (each is 1 byte when n_bits==8)
    codes = index.pq.compute_codes(data)

    return index, codes


def get_pq_codebooks(index):
    """Return PQ codebooks (centroids) for a given PQ index.

    Parameters
    ----------
    index : faiss.Index
        A FAISS index with a `pq` attribute (e.g., IndexPQ, IndexIVFPQ).

    Returns
    -------
    centroids : np.ndarray
        Array of shape (M, ksub, dsub) with dtype float32 containing the
        subquantizer codebooks. Here, 
        * M is the number of subquantizers,
        * ksub = 2**nbits is the number of centroids per subquantizer, and
        * dsub is the subvector dimension (d / M).
    """
    pq = index.pq
    M, ksub, dsub = pq.M, pq.ksub, pq.dsub
    centroids = faiss.vector_to_array(pq.centroids).reshape(M, ksub, dsub)
    return centroids


def pq_codes_to_centroid_locations(index, codes, return_reconstructed=False):
    """Map PQ codes to their hyperspace centroid locations.

    Parameters
    ----------
    index : faiss.Index
        A FAISS index with a `pq` attribute.
    codes : np.ndarray
        PQ codes of shape (n, M), dtype uint8 (or int-like). Each entry is the
        centroid index within the corresponding subquantizer.
    return_reconstructed : bool, optional
        If True, also return the reconstructed vectors obtained by concatenating
        the selected sub-centroids. By default False.

    Returns
    -------
    selected_centroids : np.ndarray
        Array of shape (n, M, dsub) giving the centroid (in original space) for
        each code and subquantizer.
    reconstructed : np.ndarray, optional
        If `return_reconstructed` is True, an array of shape (n, d) containing
        the concatenated sub-centroids for each vector. Equivalent to
        `index.pq.decode(codes)`.
    """
    centroids = get_pq_codebooks(index)
    M, ksub, dsub = centroids.shape

    # Vectorized gather of centroid rows per subquantizer using advanced indexing
    # codes: (n, M) with centroid ids in [0, ksub)
    selected_centroids = centroids[np.arange(M)[None, :], codes, :]  # (n, M, dsub)

    if return_reconstructed:
        reconstructed = selected_centroids.reshape(selected_centroids.shape[0], M * dsub)
        return selected_centroids, reconstructed

    return selected_centroids


def build_pq_index_and_get_codes_with_centroids(data,
                                                m,
                                                n_bits,
                                                metric=faiss.METRIC_INNER_PRODUCT,
                                                return_code_centroids=False,
                                                return_reconstructed=False):
    """Build a PQ index, compute codes, and optionally return centroid locations.

    Parameters
    ----------
    data : np.ndarray
        L2-normalized data matrix of shape (n, d_pad), dtype float32. Must
        satisfy d_pad % m == 0.
    m : int
        Number of subquantizers to split each vector into.
    n_bits : int
        Bits per subquantizer (e.g., 2, 4, or 8)
    metric : int, optional
        FAISS metric (e.g., METRIC_INNER_PRODUCT).
    return_code_centroids : bool, optional
        If True, also return per-code centroid locations with shape (n, M, dsub).
    return_reconstructed : bool, optional
        If True, also return reconstructed vectors of shape (n, d_pad).

    Returns
    -------
    tuple
        Returns (index, codes). If `return_code_centroids` is True,
        returns (index, codes, code_centroids). If `return_reconstructed` is
        additionally True, returns (index, codes, code_centroids, reconstructed).
    """
    index, codes = build_pq_index_and_get_codes(data, m=m, n_bits=n_bits, metric=metric)

    outputs = [index, codes]

    if return_code_centroids or return_reconstructed:
        mapped = pq_codes_to_centroid_locations(index, codes, return_reconstructed=return_reconstructed)
        if return_reconstructed:
            code_centroids, reconstructed = mapped
            outputs.extend([code_centroids, reconstructed])
        else:
            code_centroids = mapped
            outputs.append(code_centroids)

    return tuple(outputs)