from datetime import datetime
from typing import Optional

import numpy as np

from dataset.indexed_loader import IndexedNumpyLoader


class GriddedLoader(IndexedNumpyLoader):
    """
    Loader for gridded data files.

    Expected filename format:
      era5_images_{REGION}_{YYYY-MM-DD}T{HH-MM-SS}_relative_{REL}.npy
    """

    FILE_PREFIX = "era5_images_"
    LOG_NAME = "Gridded loader"

    def _skip_file(self, fname: str) -> bool:
        # Known bad file in the 7-day database
        return (self._db_path is not None and "7_days" in self._db_path
                and "era5_images_RLX_2019-12-03T10-00-00" in fname)

    def get_gridded_data(
        self,
        timestamp: datetime,
        region: str,
        hours_list: Optional[list[int]] = None,
        strict: bool = True,
    ) -> Optional[np.ndarray]:
        """Gridded data for each relative hour, stacked on axis 0 (see `_load_stacked`)."""
        return self._load_stacked(timestamp, region, hours_list, strict)
