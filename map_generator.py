import noise
import numpy as np
from scipy import fft
from scipy.ndimage import gaussian_filter

from map_data import TerrainMap, Terrain


def generate_map(width: int, height: int, seed: int = 0) -> TerrainMap:
    initial_map = TerrainMap(width, height)
    map_with_terrain = generate_terrain_types_safe(initial_map, seed)
    map_with_terrain_and_heights = generate_heights(map_with_terrain, seed)
    return map_with_terrain_and_heights

def generate_terrain_types_safe(map_to_process: TerrainMap, seed:int=0,
                                land_threshold:float=0.44,   # normalized 0..1
                                mountain_threshold:float=0.60 # normalized 0..1
                               ):
    """
    Robust terrain assignment:
    1) Compute continental mask -> normalized to [0,1], form land_mask.
    2) Compute regional/fbm mask -> normalized to [0,1].
    3) Assign: WATER if not land_mask; else MOUNTAIN if reg > mountain_threshold else PLAIN.
    """
    w, h = map_to_process.width, map_to_process.height

    # Choose frequencies relative to map size (helps portability)
    continent_freq = 1.0 / max(w, h) * 3.5   # very low freq -> big continents
    reg_freq1 = 1.0 / max(w, h) * 2.5       # medium
    reg_freq2 = 1.0 / max(w, h) * 20.0       # finer

    # Pre-allocate arrays
    cont_arr = np.zeros((h, w), dtype=np.float32)
    reg_arr = np.zeros((h, w), dtype=np.float32)

    # Fill noise arrays
    for y in range(h):
        for x in range(w):
            c = noise.pnoise2(x * continent_freq, y * continent_freq,
                              octaves=3, persistence=0.5, lacunarity=2.0, base=seed)
            # normalize to [0,1]
            cont_arr[y, x] = (c + 1.0) / 2.0

            r1 = noise.pnoise2(x * reg_freq1, y * reg_freq1, octaves=2, base=seed+10)
            r2 = noise.pnoise2(x * reg_freq2, y * reg_freq2, octaves=16, base=seed+20)

            reg =  0.95 * r1 + 0.05 * r2
            reg = (reg + 1.0) / 2.0
            reg_arr[y, x] = reg  # normalized to approx [0,1]


    # Build binary land mask from cont_arr
    land_mask = cont_arr >= land_threshold

    # Assign terrain safely
    land_count = 0
    mountain_count = 0
    plain_count = 0
    water_count = 0

    for y in range(h):
        for x in range(w):
            if not land_mask[y, x]:
                map_to_process.set_pixel_terrain(x, y, Terrain.WATER)
                water_count += 1
            else:
                land_count += 1
                if reg_arr[y, x] > mountain_threshold:
                    map_to_process.set_pixel_terrain(x, y, Terrain.MOUNTAIN)
                    mountain_count += 1
                else:
                    map_to_process.set_pixel_terrain(x, y, Terrain.PLAINS)
                    plain_count += 1

    total = w * h
    #print(f"Total: {total}; water {water_count} ({water_count/total:.2%}); land {land_count} ({land_count/total:.2%})")
    # print(f"  plains {plain_count} ({plain_count/total:.2%}); mountains {mountain_count} ({mountain_count/total:.2%})")

    # Keep this terrain distribution stored for path algorithm
    water_freq, mountain_freq, plain_freq = water_count / total, mountain_count / total, plain_count / total
    map_to_process.water_frequency = water_freq
    map_to_process.mountain_frequency = mountain_freq
    map_to_process.plain_frequency = plain_freq


    return map_to_process


def generate_heights(map_to_process: TerrainMap, rng_seed: int) -> TerrainMap:
    """
        Generate a heightmap for the terrain map, taking into account terrain types:
        - Water: relatively flat, low variance
        - Plains: low variance
        - Mountains: high variance
        """

    # 1) Compute a base elevation map (E0)
    # This is a low-frequency height map that sets the general altitude of the terrain (ensuring some variation)
    # Nearby areas are likely to have similar base heights
    # I used a relatively smooth function for this one
    width, height = map_to_process.width, map_to_process.height
    dim = max(width,height)
    base_elevation = generate_base_elevation(width, height, seed=rng_seed, amplitude=12.0, frequency=1.0/dim*1.5)

    # 2) Generate terrain masks
    # Convert discrete terrain types into binary masks:
    terrain_array = map_to_process.terrain  # shape (height, width)
    water_mask = (terrain_array == Terrain.WATER.value).astype(float)
    plains_mask = (terrain_array == Terrain.PLAINS.value).astype(float)
    mountain_mask = (terrain_array == Terrain.MOUNTAIN.value).astype(float)
    # We also apply some smoothing the masks for softer transitions
    water_mask = gaussian_filter(water_mask, sigma=3)
    plains_mask = gaussian_filter(plains_mask, sigma=3)
    mountain_mask = gaussian_filter(mountain_mask, sigma=3)

    map_to_process = generate_detail_and_apply(
        map_to_process,
        base_elevation=base_elevation,
        water_mask=water_mask,
        plains_mask=plains_mask,
        mountain_mask=mountain_mask,
        rng_seed=42,
    )


    # Compute snow mask (after heights are generated)
    # Snow appears only at altitudes above a threshold
    heights = map_to_process.heights

    # Define snow threshold relative to mountain amplitude
    # Here I just assume that this happens for very high peaks, near the amplitude max of the mountain probability waves
    snow_threshold = base_elevation.mean() + 0.9 * 12
    snow_mask = (heights >= snow_threshold).astype(np.float32)

    # Smoothen transitions by applying gaussian filters (
    snow_mask = gaussian_filter(snow_mask, sigma=2.0)
    snow_mask = np.clip(snow_mask, 0, 1)
    snow_pixels = (snow_mask > 0.5)
    map_to_process.terrain[snow_pixels] = Terrain.SNOWY_TOP.value
    return map_to_process


def generate_base_elevation(width: int, height: int, seed: int = 0, amplitude: float = 20.0, frequency: float = 0.005):
    """
    Generate a low-frequency base elevation map using Perlin noise.
    Returns a 2D numpy array of shape (height, width)
    """
    base_elevation = np.zeros((height, width), dtype=np.float32)

    for y in range(height):
        for x in range(width):
            # pnoise2 returns values in [-1, 1], multiply by amplitude
            base_elevation[y, x] = amplitude * noise.pnoise2(
                x * frequency,
                y * frequency,
                octaves=4,  # controls small-scale variation
                persistence=0.5,  # controls roughness
                lacunarity=2.0,
                base=seed
            )

    return base_elevation

def spectral_fbm(width, height, H=0.5, base_k=1.0/128.0, seed=0):
    """
    Generate a single sample of a Gaussian random field with an fractional-brownian-motion-like spectrum
    using spectral synthesis (FFT filtering of white noise).

    Parameters
    - width, height : output size in pixels
    - H : Hurst exponent (0..1). Larger H -> smoother field.
    - base_k : low-frequency rolloff (cycles per pixel). Larger base_k -> larger-scale features.
               Example: base_k = 1.0/max(width,height) gives 1 cycle per map.
    - seed : RNG seed

    Returns
    - arr: float array of shape given by (height, width), mean ~0, std ~1 to represent brownian motion samples
    """
    rng = np.random.default_rng(seed)

    # White noise (spatial)
    white_noise = rng.standard_normal((height, width))

    # Fast Fourier Transform (FFT)
    W = fft.fft2(white_noise)

    # Frequency grid (cycles per pixel)
    fy = fft.fftfreq(height)
    fx = fft.fftfreq(width)
    kx, ky = np.meshgrid(fx, fy)
    k = np.sqrt(kx * kx + ky * ky)

    # Avoid division by zero at k=0: use a small offset k0
    k0 = base_k
    # amplitude multiplier ~ |k|^{-(H+1)}, derived from PSD ~ |k|^{-(2H+2)}
    amplitude = (k + k0) ** (-(H + 1.0))

    # Apply filter in frequency domain
    W_filtered = W * amplitude

    # Inverse FFT to get spatial field
    f = fft.ifft2(W_filtered).real

    # Normalize to zero mean and unit standard deviation
    f -= f.mean()
    std = f.std()
    if std <= 0:
        std = 1.0
    f /= std

    return f

def smoothstep(x, edge0=0.2, edge1=0.8):
    t = np.clip((x - edge0) / (edge1 - edge0), 0, 1)
    return t * t * (3 - 2 * t)

def generate_detail_and_apply(map_to_process, base_elevation,
                              water_mask, plains_mask, mountain_mask,
                              rng_seed=0,
                              params=None):
    """
    Vectorized generation of detail fields + apply to map_to_process.heights.

    Inputs:
    - map_to_process: the TerrainMap object
    - base_elevation: 2D numpy array (height,width) already computed (E0)
    - water_mask, plains_mask, mountain_mask: smoothed masks (float arrays same shape)
    - rng_seed: integer seed
    - params: optional dict of tunable params

    Notes:
    - computes water_detail, plains_detail, mountain_detail (ridged, non-negative)
    - blurs detail layers slightly to remove pixel noise
    - blends with masks (normalized)
    - ensures mountains only increase elevation (final >= base + min_mountain_increase*mountain_mask)
    - writes map_to_process.heights = final_heights (float32)
    """
    h, w = base_elevation.shape
    dim = max(w, h)

    # Default params
    default_params = {
        "water_amp": 0.4,        # very small ripples
        "water_base_k": 1.0 / dim * 8.0,

        "plains_amp": 1.5,       # small undulation, higher makes the plains more chaotic (more hills)
        "plains_H": 0.9,        # smooth
        "plains_base_k": 1.0 / dim * 100.0,

        "mount_amp": 12,       # total mountain amplitude (scaled by ridged transform), higher means higher mountains
        "mount_H": 0.35,         # rougher (more variance)
        "mount_base_k": 1.0 / max(h, w) * 6.0,  # lower freq = bigger blobs of altitude variation
        "mount_ridge_power": 1.5, # sharpen ridges (>=1)

        "detail_blur_sigma": 1.2,  # blur details to lessen spikes

        # Minimum uplift for mountainous pixels (ensures mountain > base a little)
        "min_mountain_increase": 1.0
    }

    if params is None:
        params = default_params
    else:
        tmp = default_params.copy()
        tmp.update(params)
        params = tmp

    # 1) Water: small amplitude filtered noise (use spectral fBm with large base_k)
    water_field = spectral_fbm(w, h, H=0.98, base_k=params["water_base_k"], seed=rng_seed + 1)
    water_detail = params["water_amp"] * water_field

    # 2) Plains: a smooth fBm scaled
    plains_field = spectral_fbm(w, h, H=params["plains_H"], base_k=params["plains_base_k"], seed=rng_seed + 10)
    plains_detail = params["plains_amp"] * plains_field

    # 3) Mountains: a spectral fBm with a ridged transform (high variance oscillations) ensuring non-negativity
    mount_field = spectral_fbm(w, h, H=params["mount_H"], base_k=params["mount_base_k"], seed=rng_seed + 20)
    mount_field = mount_field / max(1.0, np.max(np.abs(mount_field))) # Normalize this to [-1,1]
    # Ridged transform: produces values in [0,1], classic ridged: (1 - abs(n))^p
    ridged = (1.0 - np.abs(mount_field)) ** params["mount_ridge_power"]
    mountain_detail = params["mount_amp"] * ridged # Some further sharpening

    # We blur detail layers slightly to kill single-pixel spikes
    sigma = params["detail_blur_sigma"]
    if sigma > 0:
        water_detail = gaussian_filter(water_detail, sigma=sigma)
        plains_detail = gaussian_filter(plains_detail, sigma=sigma)
        mountain_detail = gaussian_filter(mountain_detail, sigma=sigma)

    # Normalize / prepare
    mm_soft = (1.0 - np.cos(np.clip(mountain_mask, 0, 1) * np.pi)) * 0.5
    # Concentrate mountain peaks toward the center using exponent
    mountain_core_exponent = 2  # tweak: >1 sharpens center
    mountain_core = mm_soft ** mountain_core_exponent
    mm_edge = np.sqrt(mm_soft)
    mm_ramp = 0.6 * mm_edge + 0.4 * mountain_core

    # Suppress plains near mountains
    mp_ramp = plains_mask * (1.0 - mm_soft)


    # Water mask can stay as is (we want low height variation for water)
    mw_ramp = water_mask

    mountain_detail *= mm_ramp
    # Normalize so sum = 1
    sum_masks = mw_ramp + mp_ramp + mm_ramp + 1e-9
    mw = mw_ramp / sum_masks
    mp = mp_ramp / sum_masks
    mm = mm_ramp / sum_masks

    # We add the weighted details due to the terrain to the base elevation
    final = base_elevation.astype(np.float64).copy()
    final += mw * water_detail
    final += mp * plains_detail
    final += mm * mountain_detail

    # We ensure mountains are at least a small amount above base (softly)
    min_up = params["min_mountain_increase"]
    final = np.maximum(final, base_elevation + min_up * mm) # Because Mm is soft (0..1), require final >= base + min_up * Mm

    # Some light smoothing over entire heightmap to remove tiny cliffs
    final = gaussian_filter(final, sigma=0.5)

    # We write back to map_to_process
    try:
        map_to_process.heights[:, :] = final.astype(np.float32)
    except Exception:
        # fallback: set via set_pixel_height (slower)
        for yy in range(h):
            for xx in range(w):
                map_to_process.set_pixel_height(xx, yy, float(final[yy, xx]))

    return map_to_process