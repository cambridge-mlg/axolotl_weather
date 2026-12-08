import os
from typing import Any, Optional

import torch

from utils.dist_utils import print0
from utils.file_utils import check_schema_validity, extract_complete_files_mcq, normalize_mcq_json
from dataset.aurora_loader import AuroraLatentLoader
from dataset.gridded_loader import GriddedLoader
from dataset.statistics_loader import StatisticsLoader


def _is_valid_data_source(path: str) -> bool:
    """Accept either a directory or an existing .db SQLite file."""
    return os.path.isdir(path) or (os.path.isfile(path) and str(path).endswith('.db'))

class MCQDataset(torch.utils.data.Dataset):
    def __init__(self,
                 mcq_schema_path: str,
                 config: str,
                 latents_data_path: str,
                 gridded_data_path: Optional[str] = None,
                 stats_data_path: Optional[str] = None,
                 split: str = "train",
                 train_range: str = "all"):

        if not _is_valid_data_source(mcq_schema_path):
            raise ValueError(f"'mcq_schema_path' not found: {mcq_schema_path}")

        if config not in ['no_weather_0','no_weather_ft', 'statistics_0', 'statistics_ft', 'gridded_ft', 'latents_ft']:
            raise ValueError(f"Invalid config: {config}. Must be one of ['no_weather_0', 'no_weather_ft', 'statistics_0', 'statistics_ft', 'gridded_ft', 'latents_ft'].")

        if not _is_valid_data_source(latents_data_path):
            raise ValueError(f"'latents_data_path' not found: {latents_data_path}")

        if config == 'gridded_ft':
            if not _is_valid_data_source(gridded_data_path):
                raise ValueError(f"'gridded_data_path' not found: {gridded_data_path}")

        if 'statistics' in config:
            if not _is_valid_data_source(stats_data_path):
                raise ValueError(f"'stats_data_path' not found: {stats_data_path}")
        
        if split not in ["train", "val", "test_time", "test_region", "ranking"]:
            raise ValueError(f"Invalid split: {split}. Must be one of 'train', 'val', or 'test_time', 'test_region', 'ranking'.")
        
        self.mcq_schema_path = mcq_schema_path
        self.config = config
        self.latents_data_path = latents_data_path
        self.gridded_data_path = gridded_data_path
        self.stats_data_path = stats_data_path
        self.split = split

        if self.split == "train":
            start_year = 2007
            end_year = 2020
            if train_range != "all":
                try:
                    start_year, end_year = map(int, train_range.split('-'))
                except ValueError:
                    raise ValueError(f"Invalid train_range format: {train_range}. Expected format is 'YYYY-YYYY'.")
            self.time_region_split = (list(range(start_year, end_year + 1)), ["OKX", "HUN", "APX", "MHX", "RLX", "CLE", "BTV"])
        elif self.split == "val":
            self.time_region_split = ([2021], ["OKX", "HUN", "APX", "MHX", "RLX", "CLE", "BTV"])
        elif self.split == "test_time" or self.split == "ranking":
            self.time_region_split = ([2022], ["OKX", "HUN", "APX", "MHX", "RLX", "CLE", "BTV"])
        elif self.split == "test_region":
            self.time_region_split = ([2021, 2022], ["JAX", "CAR", "IND"])
        
        self._load_mcq_data()

        if self.split == "val":
            n_samples = 4_000
            step = len(self.schema_dicts) // n_samples
            self.schema_dicts = self.schema_dicts[::step]

    def _filter_by_loader_keys(self, valid_keys: set, loader_name: str) -> None:
        before = len(self.schema_dicts)
        self.schema_dicts = [
            s for s in self.schema_dicts
            if (s["region"], s["utc_timestamp"]) in valid_keys
        ]
        dropped = before - len(self.schema_dicts)
        if dropped:
            print0(f"MCQDataset: Dropped {dropped} samples with no complete {loader_name} entry.")

    def _load_mcq_data(self):
        aurora_ds = AuroraLatentLoader(self.latents_data_path)

        # Find all schemas where we have complete latents  -> have files for all time deltas
        all_data_results = extract_complete_files_mcq(self.mcq_schema_path, aurora_ds.file_index)
        self.schema_dicts: list[dict[str, Any]] = []
        for schema_i in all_data_results:
            cond = schema_i["utc_timestamp"].year in self.time_region_split[0] and schema_i["region"] in self.time_region_split[1]
            schema_i["mcq_json"] = normalize_mcq_json(schema_i["mcq_json"])
            if cond and check_schema_validity(schema_i["mcq_json"]):
                self.schema_dicts.append(schema_i)
     
        if self.config == 'latents_ft':
            self.aurora_ds = aurora_ds
        elif self.config == 'gridded_ft':
            self.gridded_ds = GriddedLoader(self.gridded_data_path)
            self._filter_by_loader_keys(self.gridded_ds.get_complete_keys(), "gridded data")
        elif 'statistics' in self.config:
            self.stats_ds = StatisticsLoader(self.stats_data_path)
            self._filter_by_loader_keys(self.stats_ds.get_complete_keys(), "statistics")
            
    def __len__(self):
        return len(self.schema_dicts)
    
    def __getitem__(self, idx: int):
        result = self.schema_dicts[idx].copy()
        if self.config == 'latents_ft':
            result["aurora_latents"] = self.aurora_ds.get_aurora_latent(timestamp=result["utc_timestamp"], region=result["region"])
        elif self.config == 'gridded_ft':
            result["gridded_data"] = self.gridded_ds.get_gridded_data(timestamp=result["utc_timestamp"], region=result["region"])
        elif 'statistics' in self.config:
            result["stats_text"] = self.stats_ds.get_statistics(timestamp=result["utc_timestamp"], region=result["region"])
            if self.stats_ds._db_path is not None:
                result["_stats_db_path"] = self.stats_ds._db_path

        return result
    