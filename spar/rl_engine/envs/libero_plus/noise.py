from __future__ import annotations

import ctypes
from io import BytesIO

# Import Wand before cv2 when available: ImageMagick's gobject requires a newer glib than
# opencv-python's bundled copy; loading Wand first ensures system/conda glib serves both.
try:
    from wand.api import library as wandlibrary  # type: ignore[import-not-found]
    from wand.image import Image as WandImage  # type: ignore[import-not-found]
except ImportError:
    wandlibrary = None
    WandImage = None

import numpy as np
from PIL import Image


class SensorNoise:
    """Deterministic LIBERO-Plus sensor noise on one square RGB frame at benchmark severity tables."""

    REFERENCE_SIZE = 256
    LEVELS_PER_TYPE = 10
    MOTION_ANGLE_DEG = 45
    FOG_WIBBLE = 100.0
    MOTION_BLUR_LEVELS = [(5, 2), (8, 3), (10, 4), (12, 5), (15, 6), (18, 8), (20, 10), (25, 12), (30, 15), (35, 20)]
    GAUSSIAN_BLUR_LEVELS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    ZOOM_BLUR_LEVELS = [
        np.arange(1, 1.11, 0.01),
        np.arange(1, 1.16, 0.01),
        np.arange(1, 1.21, 0.02),
        np.arange(1, 1.26, 0.02),
        np.arange(1, 1.31, 0.03),
        np.arange(1, 1.36, 0.01),
        np.arange(1, 1.41, 0.01),
        np.arange(1, 1.46, 0.02),
        np.arange(1, 1.51, 0.02),
        np.arange(1, 1.56, 0.03),
    ]
    FOG_LEVELS = [
        (0.5, 3),
        (1.0, 2.8),
        (1.5, 2.5),
        (2.0, 2.2),
        (2.5, 2.0),
        (3.0, 1.8),
        (3.5, 1.6),
        (4.0, 1.5),
        (4.5, 1.4),
        (5.0, 1.3),
    ]
    GLASS_BLUR_LEVELS = [
        (0.5, 1, 3),
        (0.7, 1, 3),
        (0.9, 2, 3),
        (1.0, 2, 2),
        (1.1, 3, 2),
        (1.3, 3, 2),
        (1.5, 4, 2),
        (1.8, 4, 2),
        (2.2, 5, 1),
        (2.5, 5, 1),
    ]

    def __init__(self, noise_id: int, frame: np.ndarray, generator: np.random.Generator) -> None:
        noise_types = (self._motion_blur, self._gaussian_blur, self._zoom_blur, self._fog, self._glass_blur)
        if not (1 <= noise_id <= len(noise_types) * self.LEVELS_PER_TYPE):
            raise ValueError(f"Unsupported LIBERO-Plus noise_id={noise_id}; expected 1..{len(noise_types) * self.LEVELS_PER_TYPE}")

        self.noise_type = noise_types[(noise_id - 1) // self.LEVELS_PER_TYPE]
        self.level = (noise_id - 1) % self.LEVELS_PER_TYPE
        self.frame = frame
        self.scale = frame.shape[0] / self.REFERENCE_SIZE
        self.generator = generator

    def apply(self) -> np.ndarray:
        """Return the corrupted RGB frame as uint8."""
        return np.clip(self.noise_type(), 0, 255).astype(np.uint8)

    def _motion_blur(self) -> np.ndarray:
        if wandlibrary is None or WandImage is None:
            raise RuntimeError(
                "LIBERO-Plus motion blur noise (noise_id 1..10) requires `Wand` + ImageMagick (`pip install Wand`)."
            )
        import cv2  # type: ignore[import-not-found]

        wandlibrary.MagickMotionBlurImage.argtypes = (
            ctypes.c_void_p,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
        )
        radius, sigma = self.MOTION_BLUR_LEVELS[self.level]
        png = BytesIO()
        Image.fromarray(self.frame).save(png, format="PNG")

        with WandImage(blob=png.getvalue()) as wand_image:
            angle = float(self.generator.uniform(-self.MOTION_ANGLE_DEG, self.MOTION_ANGLE_DEG))
            wandlibrary.MagickMotionBlurImage(wand_image.wand, radius * self.scale, sigma * self.scale, angle)
            blurred_blob = wand_image.make_blob()
        blurred_frame = cv2.imdecode(np.frombuffer(blurred_blob, np.uint8), cv2.IMREAD_UNCHANGED)
        return blurred_frame[..., [2, 1, 0]] if blurred_frame.ndim == 3 else np.stack([blurred_frame] * 3, axis=-1)

    def _gaussian_blur(self) -> np.ndarray:
        from skimage.filters import gaussian  # type: ignore[import-not-found]

        return (
            gaussian(self.frame / 255.0, sigma=self.GAUSSIAN_BLUR_LEVELS[self.level] * self.scale, channel_axis=-1)
            * 255
        )

    def _zoom_blur(self) -> np.ndarray:
        frame = (self.frame / 255.0).astype(np.float32)
        factors = self.ZOOM_BLUR_LEVELS[self.level]
        zoom_sum = np.zeros_like(frame)
        for factor in factors:
            zoom_sum += self._clipped_zoom(frame, float(factor))
        return (frame + zoom_sum) / (len(factors) + 1) * 255

    @staticmethod
    def _clipped_zoom(frame: np.ndarray, factor: float) -> np.ndarray:
        from scipy.ndimage import zoom as scizoom  # type: ignore[import-not-found]

        size = frame.shape[0]
        crop_size = int(np.ceil(size / float(factor)))
        top = (size - crop_size) // 2
        zoomed_frame = scizoom(frame[top : top + crop_size, top : top + crop_size], (factor, factor, 1), order=1)
        trim = (zoomed_frame.shape[0] - size) // 2
        return zoomed_frame[trim : trim + size, trim : trim + size]

    def _fog(self) -> np.ndarray:
        strength, wibble_decay = self.FOG_LEVELS[self.level]
        frame = self.frame / 255.0
        brightest_value = float(frame.max())
        map_size = 1 << int(np.ceil(np.log2(max(frame.shape[:2]))))
        fog_map = self._plasma_fractal(map_size, wibble_decay)[: frame.shape[0], : frame.shape[1], None]
        foggy_frame = frame + strength * fog_map
        return np.clip(foggy_frame * brightest_value / max(brightest_value + strength, 1e-8), 0, 1) * 255

    def _plasma_fractal(self, map_size: int, wibble_decay: float) -> np.ndarray:
        heights = np.empty((map_size, map_size), dtype=np.float64)
        heights[0, 0] = 0.0
        step_size = map_size
        wibble = self.FOG_WIBBLE

        while step_size >= 2:
            half_step = step_size // 2
            corners = heights[0:map_size:step_size, 0:map_size:step_size]
            centers = heights[half_step:map_size:step_size, half_step:map_size:step_size]
            square_sums = corners + np.roll(corners, shift=-1, axis=0)
            square_sums += np.roll(square_sums, shift=-1, axis=1)
            heights[half_step:map_size:step_size, half_step:map_size:step_size] = self._wibbled_mean(square_sums, wibble)
            row_sums = centers + np.roll(centers, 1, axis=0) + corners + np.roll(corners, -1, axis=1)
            heights[0:map_size:step_size, half_step:map_size:step_size] = self._wibbled_mean(row_sums, wibble)
            column_sums = centers + np.roll(centers, 1, axis=1) + corners + np.roll(corners, -1, axis=0)
            heights[half_step:map_size:step_size, 0:map_size:step_size] = self._wibbled_mean(column_sums, wibble)
            step_size //= 2
            wibble /= wibble_decay

        heights -= heights.min()
        denom = heights.max()
        return heights / denom if denom > 0 else heights

    def _wibbled_mean(self, neighbour_sums: np.ndarray, wibble: float) -> np.ndarray:
        return neighbour_sums / 4.0 + wibble * self.generator.uniform(-wibble, wibble, neighbour_sums.shape)

    def _glass_blur(self) -> np.ndarray:
        from skimage.filters import gaussian  # type: ignore[import-not-found]

        sigma, max_shift, iteration_n = self.GLASS_BLUR_LEVELS[self.level]
        sigma, max_shift = sigma * self.scale, max(1, int(round(max_shift * self.scale)))
        frame = np.uint8(gaussian(self.frame / 255.0, sigma=sigma, channel_axis=-1) * 255)
        height, width = frame.shape[:2]
        rows, columns = np.mgrid[max_shift : height - max_shift, max_shift : width - max_shift]

        for _ in range(iteration_n):
            row_shifts = self.generator.integers(-max_shift, max_shift, size=rows.shape)
            column_shifts = self.generator.integers(-max_shift, max_shift, size=columns.shape)
            frame[max_shift : height - max_shift, max_shift : width - max_shift] = frame[
                rows + row_shifts, columns + column_shifts
            ]

        return np.clip(gaussian(frame / 255.0, sigma=sigma, channel_axis=-1), 0, 1) * 255
