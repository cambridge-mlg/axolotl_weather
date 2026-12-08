from datetime import datetime
from typing import Optional

import numpy as np

from dataset.indexed_loader import IndexedNumpyLoader


class AuroraLatentLoader(IndexedNumpyLoader):
    """
    Loader for Aurora latent files.

    Expected filename format:
      latents_{REGION}_{YYYY-MM-DD}T{HH-MM-SS}_relative_{REL}.npy

    Example:
      latents_CAR_2007-01-02T18-00-00_relative_0.npy
    """

    FILE_PREFIX = "latents_"
    LOG_NAME = "Aurora latent loader"

    def get_aurora_latent(
        self,
        timestamp: datetime,
        region: str,
        hours_list: Optional[list[int]] = None,
        strict: bool = True,
    ) -> Optional[np.ndarray]:
        """Aurora latents for each relative hour, stacked on axis 0 (see `_load_stacked`)."""
        return self._load_stacked(timestamp, region, hours_list, strict)
