from datetime import datetime
from pathlib import Path
from typing import Optional

from dataset.indexed_loader import IndexedFileLoader


class StatisticsLoader(IndexedFileLoader):
    """
    Loader for statistics files. Returns file paths (or database filenames), not their contents.

    Expected filename format:
      era5_statistics_{REGION}_{YYYY-MM-DD}T{HH-MM-SS}_relative_{REL}.json
    """

    FILE_PREFIX = "era5_statistics_"
    FILE_EXT = ".json"
    LOG_NAME = "StatisticsLoader"

    def get_statistics(self,
                            timestamp: datetime,
                            region: str,
                            hours_list: Optional[list[int]] = None) -> list[Path | str]:
        """
        Get filepaths for statistics for 4 time points relative to the given timestamp.

        Args:
            timestamp: Reference timestamp
            region: Region code (e.g., 'OKX')
            hours_list: List of hours relative to the reference timestamp

        Returns:
            List of paths in the same order as hours_list.
            Example (default order): [-12, 0, 12, 24]
        """
        if hours_list is None:
            hours_list = self.DEFAULT_HOURS_LIST

        if region not in self.file_index:
            raise KeyError(f"Unknown region '{region}'. Available: {sorted(self.file_index.keys())}...")

        if timestamp not in self.file_index[region]:
            # Helpful message: show a nearby sample if available
            available = sorted(self.file_index[region].keys())
            hint = available[0] if available else None
            raise KeyError(
                f"No base timestamp {timestamp} for region '{region}'. "
                f"{'Example available: ' + str(hint) if hint else 'No timestamps indexed for this region.'}"
            )

        rel_map: dict[int, Path | str] = self.file_index[region][timestamp]

        list_paths: list[Path | str] = []
        for h in hours_list:
            p = rel_map.get(h)
            if p is None:
                raise KeyError(f"Missing relative hour {h} for timestamp {timestamp} and region {region}")
            list_paths.append(p)

        return list_paths
