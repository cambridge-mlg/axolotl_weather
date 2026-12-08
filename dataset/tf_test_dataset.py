import csv
import json
import os
import re
from typing import Any, Optional

import torch

from utils.dist_utils import print0
from utils.file_utils import (GEN_SCHEMA_RE, clean_llm_json, parse_ts,
                              round_to_nearest_hour, utc_to_local_friendly)
from utils.region_utils import REGION_MAPPING
from dataset.aurora_loader import AuroraLatentLoader
from dataset.gridded_loader import GriddedLoader
from dataset.statistics_loader import StatisticsLoader


def _is_valid_data_source(path: str) -> bool:
    """Accept either a directory or an existing .db SQLite file."""
    return os.path.isdir(path) or (os.path.isfile(path) and str(path).endswith('.db'))


class TFForecastTestDataset(torch.utils.data.Dataset):
    """Test-time dataset for the ``mcq_tf`` task that reads forecast statements
    from a CSV file instead of constructing them from the MCQ schemas.

    The CSV has two columns: a filename (an AFD ``..._schema.json`` name, as
    produced by the ``gen`` task) and a forecast cell. The forecast cell is a
    JSON string of the form ``{"variable": ..., "forecast": ...}``. Each row
    becomes one True/False query: the ``forecast`` text is the statement shown
    to the model, and the associated weather data (latents / gridded data / statistics) is
    loaded exactly as in training. Region, timestamp and local time are parsed
    from the filename, so the MCQ database is not required.
    """

    def __init__(self,
                 csv_path: str,
                 config: str,
                 latents_data_path: str,
                 gridded_data_path: Optional[str] = None,
                 stats_data_path: Optional[str] = None):

        if not (os.path.isfile(csv_path) and str(csv_path).endswith('.csv')):
            raise ValueError(f"'csv_path' not found or not a .csv file: {csv_path}")

        if config not in ['no_weather_0','no_weather_ft', 'statistics_0', 'statistics_ft', 'gridded_ft', 'latents_ft']:
                    raise ValueError(f"Invalid config: {config}. Must be one of ['no_weather_0', 'no_weather_ft', 'statistics_0', 'statistics_ft', 'gridded_ft', 'latents_ft'].")

        if not _is_valid_data_source(latents_data_path):
            raise ValueError(f"'latents_data_path' not found: {latents_data_path}")

        if config == 'gridded_ft' and not _is_valid_data_source(gridded_data_path):
            raise ValueError(f"'gridded_data_path' not found: {gridded_data_path}")

        if 'statistics' in config and not _is_valid_data_source(stats_data_path):
            raise ValueError(f"'stats_data_path' not found: {stats_data_path}")

        self.csv_path = csv_path
        self.config = config
        self.latents_data_path = latents_data_path
        self.gridded_data_path = gridded_data_path
        self.stats_data_path = stats_data_path

        self._load_data()

    def _parse_fname(self, fname: str) -> Optional[dict[str, Any]]:
        """Parse region/timestamp/local time from an AFD gen schema filename."""
        m = GEN_SCHEMA_RE.match(fname)
        if not m:
            return None
        region = m.group("region")
        if region not in REGION_MAPPING:
            return None
        utc_ts = round_to_nearest_hour(parse_ts(m.group("ts")))
        _, offset = REGION_MAPPING[region]
        return {
            "region": region,
            "utc_timestamp": utc_ts,
            "local_ts": utc_to_local_friendly(utc_ts, offset),
        }

    @staticmethod
    def _extract_fields(cell: str) -> Optional[tuple[str, str]]:
        """Extract (variable, forecast) from a forecast cell.

        The cell is normally a ``{"variable": ..., "forecast": ...}`` JSON
        string, but generations are sometimes malformed or truncated (missing
        the closing quote/brace). Fall back to ``clean_llm_json`` and then a
        tolerant regex so such rows are still recovered."""
        for candidate in (cell, clean_llm_json(cell)):
            try:
                parsed = json.loads(candidate)
                return str(parsed["variable"]), str(parsed["forecast"])
            except (json.JSONDecodeError, KeyError, TypeError):
                pass
        var_m = re.search(r'"variable"\s*:\s*"([^"]*)"', cell)
        fc_m = re.search(r'"forecast"\s*:\s*"(.*)', cell, re.DOTALL)
        if var_m and fc_m:
            forecast = fc_m.group(1).strip()
            # Drop a trailing closing quote/brace if the JSON was well-formed.
            forecast = re.sub(r'"\s*}?\s*$', "", forecast).strip()
            return var_m.group(1), forecast
        return None

    def _read_csv_rows(self) -> list[tuple[str, str, str]]:
        """Return (fname, variable, forecast) for each parseable CSV row."""
        rows: list[tuple[str, str, str]] = []
        skipped = 0
        with open(self.csv_path, newline="") as handle:
            reader = csv.reader(handle)
            next(reader, None)  # skip header
            for record in reader:
                if len(record) < 2:
                    skipped += 1
                    continue
                fields = self._extract_fields(record[1])
                if fields is None:
                    skipped += 1
                    continue
                variable, forecast = fields
                rows.append((record[0], variable, forecast))
        if skipped:
            print0(f"TFForecastTestDataset: Skipped {skipped} unparseable CSV rows.")
        return rows

    def _load_data(self):
        self.aurora_ds = AuroraLatentLoader(self.latents_data_path)
        complete_keys = self.aurora_ds.get_complete_keys()

        if self.config == 'gridded_ft':
            self.gridded_ds = GriddedLoader(self.gridded_data_path)
            complete_keys = complete_keys & self.gridded_ds.get_complete_keys()
        elif 'statistics' in self.config:
            self.stats_ds = StatisticsLoader(self.stats_data_path)
            complete_keys = complete_keys & self.stats_ds.get_complete_keys()

        self.schema_dicts: list[dict[str, Any]] = []
        no_parse = no_latents = 0
        for fname, variable, forecast in self._read_csv_rows():
            meta = self._parse_fname(fname)
            if meta is None:
                no_parse += 1
                continue
            if (meta["region"], meta["utc_timestamp"]) not in complete_keys:
                no_latents += 1
                continue
            self.schema_dicts.append({
                "fname": fname,
                "variable": variable,
                "tf_statement": forecast,
                **meta,
            })

        print0(f"TFForecastTestDataset: Loaded {len(self.schema_dicts)} forecast statements "
               f"from {self.csv_path} (dropped {no_parse} unparseable filenames, "
               f"{no_latents} with no complete weather data).")

    def __len__(self):
        return len(self.schema_dicts)

    def __getitem__(self, idx: int):
        result = self.schema_dicts[idx].copy()
        if self.config == 'latents_ft':
            result["aurora_latents"] = self.aurora_ds.get_aurora_latent(timestamp=result["utc_timestamp"], region=result["region"])
        if self.config == 'gridded_ft':
            result["gridded_data"] = self.gridded_ds.get_gridded_data(timestamp=result["utc_timestamp"], region=result["region"])
        if 'statistics' in self.config:
            result["stats_text"] = self.stats_ds.get_statistics(timestamp=result["utc_timestamp"], region=result["region"])
            if self.stats_ds._db_path is not None:
                result["_stats_db_path"] = self.stats_ds._db_path
        return result
