import os
import re
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np

from utils.dist_utils import print0
from utils.db_utils import read_from_db, FileStore


class IndexedFileLoader:
    """
    Base class for loaders of per-(region, timestamp, relative hour) files.

    Expected filename format:
      {FILE_PREFIX}{REGION}_{YYYY-MM-DD}T{HH-MM-SS}_relative_{REL}{FILE_EXT}

    Example (FILE_PREFIX="latents_", FILE_EXT=".npy"):
      latents_CAR_2007-01-02T18-00-00_relative_0.npy

    Files are read from a directory or from a SQLite .db file (see utils.db_utils.FileStore).
    Only (region, timestamp) entries that have every hour in DEFAULT_HOURS_LIST are kept.

    Subclasses set FILE_PREFIX, FILE_EXT and LOG_NAME, and may override _skip_file().
    """

    DEFAULT_HOURS_LIST: list[int] = [-12, 0, 12, 24]
    FILE_PREFIX: str
    FILE_EXT: str
    LOG_NAME: str

    def __init__(self, data_dir: str):
        """
        Args:
            data_dir: Path to directory containing the files, or path to a SQLite .db file
        """
        if os.path.isdir(data_dir):
            self.data_dir = Path(data_dir)
            self._db_path: str | None = None
            self._store: FileStore | None = None
        else:
            self.data_dir = None
            self._db_path = str(data_dir)
            # Lazy connection — created per-process after DataLoader fork.
            self._store = FileStore(self._db_path)

        # Index: { region: { base_datetime: { rel_hour: filepath_or_filename } } }
        self.file_index: dict[str, dict[datetime, dict[int, Path | str]]] = {}

        # Build index on initialization
        self._build_index()
        self._prune_incomplete()

    def _skip_file(self, fname: str) -> bool:
        """Return True to leave a matching file out of the index."""
        return False

    def _build_index(self) -> None:
        """Build an index of all files by region, base timestamp, and relative hour."""
        pattern = re.compile(
            rf"^{re.escape(self.FILE_PREFIX)}"
            r"(?P<region>[A-Z]{3})_"
            r"(?P<ts>\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2})_"
            rf"relative_(?P<rel>-?\d+){re.escape(self.FILE_EXT)}$"
        )

        if self._db_path is not None:
            # Enumerate filenames from SQLite using a temporary connection that is
            # closed before any DataLoader workers are forked.
            entries = [(fname, fname) for fname in read_from_db(self._db_path, mode='list_filenames')]  # plain filename string
        else:
            entries = [(path.name, path) for path in self.data_dir.glob(f"{self.FILE_PREFIX}*_relative_*{self.FILE_EXT}")]  # Path object

        file_count = 0
        bad_count = 0
        for fname, path_or_name in entries:
            if self._skip_file(fname):
                continue
            m = pattern.match(fname)
            if not m:
                bad_count += 1
                continue
            region = m.group("region")
            base_ts = datetime.strptime(m.group("ts"), "%Y-%m-%dT%H-%M-%S")
            rel = int(m.group("rel"))
            self.file_index.setdefault(region, {}).setdefault(base_ts, {})[rel] = path_or_name
            file_count += 1

        print0(
            f"{self.LOG_NAME}: Indexed {file_count} files across {len(self.file_index)} regions. "
            f"Ignored {bad_count} non-matching files."
        )

    def _prune_incomplete(self) -> None:
        """Remove (region, timestamp) entries missing any of DEFAULT_HOURS_LIST relative hours."""
        required = set(self.DEFAULT_HOURS_LIST)
        pruned = 0
        for region in list(self.file_index.keys()):
            for ts in list(self.file_index[region].keys()):
                if not required.issubset(self.file_index[region][ts].keys()):
                    del self.file_index[region][ts]
                    pruned += 1
            if not self.file_index[region]:
                del self.file_index[region]
        if pruned:
            print0(f"{self.LOG_NAME}: Pruned {pruned} incomplete (region, timestamp) entries.")

    def get_complete_keys(self) -> set[tuple[str, datetime]]:
        """Return set of (region, timestamp) pairs that have all required relative hours."""
        return {(region, ts) for region, ts_map in self.file_index.items() for ts in ts_map}

    def get_available_regions(self) -> list[str]:
        """Get list of all available region codes."""
        return sorted(self.file_index.keys())

    def get_available_timestamps(self, region: str) -> list[datetime]:
        """Get list of all available base timestamps for a region."""
        if region in self.file_index:
            return sorted(self.file_index[region].keys())
        return []

    def get_available_relatives(self, region: str, timestamp: datetime) -> list[int]:
        """Get available relative-hour keys for a (region, base timestamp)."""
        if region not in self.file_index:
            return []
        if timestamp not in self.file_index[region]:
            return []
        return sorted(self.file_index[region][timestamp].keys())

    def get_timestamps_by_year(self, region: str) -> dict[int, int]:
        """Get count of base timestamps per year for a given region."""
        if region not in self.file_index:
            return {}

        year_counts: dict[int, int] = {}
        for ts in self.file_index[region].keys():
            year_counts[ts.year] = year_counts.get(ts.year, 0) + 1
        return dict(sorted(year_counts.items()))

    def get_all_timestamps_by_year(self) -> dict[str, dict[int, int]]:
        """Get count of base timestamps per year for all regions."""
        return {region: self.get_timestamps_by_year(region) for region in self.get_available_regions()}

    def get_year_range(self, region: str) -> tuple[Optional[int], Optional[int]]:
        """Get the year range (min, max) for a region based on base timestamps."""
        if region not in self.file_index or not self.file_index[region]:
            return (None, None)

        years = [ts.year for ts in self.file_index[region].keys()]
        return (min(years), max(years))


class IndexedNumpyLoader(IndexedFileLoader):
    """IndexedFileLoader for .npy files, with loading of the arrays stacked across relative hours."""

    FILE_EXT = ".npy"

    def _load_array(self, region: str, base_ts: datetime, rel_hour: int) -> np.ndarray:
        """
        Load a single array from disk.

        Args:
            region: Region code (e.g., 'CAR')
            base_ts: Base timestamp (e.g., 2007-01-02 18:00:00)
            rel_hour: Relative hour key (e.g., -12, 0, 12, 24)

        Returns:
            Numpy array (whatever shape is stored in file, e.g. (4, 4, 4, 1024))
        """
        if region not in self.file_index or base_ts not in self.file_index[region]:
            raise ValueError(f"Missing base timestamp for region={region}, base_ts={base_ts}")

        rel_map = self.file_index[region][base_ts]
        if rel_hour not in rel_map:
            raise ValueError(
                f"Missing relative={rel_hour} for region={region}, base_ts={base_ts}. "
                f"Available relatives: {sorted(rel_map.keys())}"
            )

        path_or_name = rel_map[rel_hour]
        if self._store is not None:
            return self._store.read_numpy(path_or_name)
        return np.load(path_or_name, allow_pickle=False)

    def _load_stacked(
        self,
        timestamp: datetime,
        region: str,
        hours_list: Optional[list[int]] = None,
        strict: bool = True,
    ) -> Optional[np.ndarray]:
        """
        Load the arrays for several relative time points of the given base timestamp.

        Args:
            timestamp: Base timestamp (matches the filename datetime chunk)
            region: Region code (e.g., 'CAR')
            hours_list: Relative hours to fetch (default DEFAULT_HOURS_LIST)
            strict: If True, raise on missing relatives. If False, return None if anything missing.

        Returns:
            np.ndarray stacked on axis=0 with shape (len(hours_list), ...),
            e.g. (4, 4, 4, 4, 1024) if each file is (4, 4, 4, 1024).
            If strict=False and any file is missing, returns None.
        """
        if hours_list is None:
            hours_list = self.DEFAULT_HOURS_LIST

        try:
            arrays = [self._load_array(region, timestamp, h) for h in hours_list]
        except ValueError:
            if strict:
                raise
            return None

        return np.stack(arrays, axis=0)
