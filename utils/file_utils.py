import os
import json
import re
from pathlib import Path

from typing import Optional, Any

from datetime import datetime, timedelta
import math
import numpy as np

from utils.region_utils import REGION_MAPPING
from utils.db_utils import read_from_db


MCQ_SCHEMA_RE = re.compile(
    r'^AFD(?P<region>[A-Z]{3})_(?P<ts>\d{12})_(?:schema_)?mcq_(?P<var>[a-z]+)\.json$'
)

MCQ_SCHEMA_RE_2 = re.compile(
    r'^AFD(?P<region>[A-Z]{3})_(?P<ts>\d{12})_schema_mcq_(?P<var>[a-zA-Z0-9_]+?)_(?P<id>[a-zA-Z0-9]{12})\.json$'
)

GEN_SCHEMA_RE = re.compile(
    r'^AFD(?P<region>[A-Z]{3})_(?P<ts>\d{12})_schema\.json$'
)

STATS_TS_REL_PATTERN = re.compile(
    r"^era5_statistics_"
    r"(?P<region>[A-Z]{3})_"
    r"(?P<ts>\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2})_"
    r"relative_(?P<rel>-?\d+)\.json$"
)


def _parse_ts_from_path(path: str) -> datetime:
    """
    Extract the *true* UTC timestamp from a statistics filepath by:
      1) parsing the base timestamp chunk in the filename, and
      2) adding the relative offset hours (which may be negative).

    Example:
      era5_statistics_OKX_2022-01-03T17-00-00_relative_-12.json
      -> base 2022-01-03 17:00:00 + (-12h) = 2022-01-03 05:00:00
    """
    name = Path(path).name
    m = STATS_TS_REL_PATTERN.match(name)
    if not m:
        raise ValueError(f"Cannot parse timestamp/relative from filename: {path}")

    base_ts = parse_ts(m.group("ts"), fmt="%Y-%m-%dT%H-%M-%S")
    rel_hours = int(m.group("rel"))

    return base_ts + timedelta(hours=rel_hours)


def _flatten_to_str(x) -> str:
    """Coerce a possibly-nested LLM JSON value into plain text by joining leaf strings."""
    if isinstance(x, str):
        return x.strip()
    if isinstance(x, dict):
        return " ".join(s for v in x.values() if (s := _flatten_to_str(v)))
    if isinstance(x, list):
        return " ".join(s for v in x if (s := _flatten_to_str(v)))
    return str(x).strip()


def normalize_mcq_json(mcq_json: dict) -> dict:
    """Coerce correct_answer/incorrect_answers entries into plain strings."""
    if not isinstance(mcq_json, dict):
        return mcq_json
    fixed = dict(mcq_json)
    if "correct_answer" in fixed and not isinstance(fixed["correct_answer"], str):
        fixed["correct_answer"] = _flatten_to_str(fixed["correct_answer"])
    if "incorrect_answers" in fixed and isinstance(fixed["incorrect_answers"], list):
        fixed["incorrect_answers"] = [
            a if isinstance(a, str) else _flatten_to_str(a)
            for a in fixed["incorrect_answers"]
        ]
    return fixed


def check_schema_validity(response_schema: dict[str, Any]) -> bool:
    if "incorrect_answers" not in response_schema or "correct_answer" not in response_schema:
        return False

    incorrect_answers = response_schema["incorrect_answers"]
    if not isinstance(incorrect_answers, list) or not isinstance(response_schema["correct_answer"], str):
        return False
    if len(incorrect_answers) != 3:
        return False
    if not all(isinstance(a, str) and a.strip() for a in incorrect_answers):
        return False

    correct = response_schema["correct_answer"].strip()
    if not correct:
        return False
    
    return True


def round_to_nearest_hour(dt: datetime):
    # Round to nearest hour; half up (>= 30 minutes rounds up)
    if dt.minute >= 30 or (dt.minute == 29 and dt.second >= 30):
        dt = dt.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    else:
        dt = dt.replace(minute=0, second=0, microsecond=0)
    return dt


def parse_ts(ts_str: str, fmt: str = "%Y%m%d%H%M") -> datetime:
    return datetime.strptime(ts_str, fmt)


def extract_stats(result: dict[str, Any], stat_type: str = "mean") -> list[dict[str, Any]]:
    """
    Read the statistics jsons and return a series of:
      (local_time_str, temp_f, wind_speed_mph, wind_dir_compass, pressure_hpa, relative_humidity)

    Assumes stats_json['weather_statistics'] already contains:
      - 2m_temperature in Kelvin
      - 10m_wind_speed in mph
      - 10m_wind_compass as a compass string
      - mean_sea_level_pressure in Pa
      - relative_humidity in %
    """
    _, offset = REGION_MAPPING[result["region"]]
    db_path: str | None = result.get("_stats_db_path")
    stats_series = []

    for stats_path in result["stats_text"]:
        if db_path is not None:
            stats_json = read_from_db(db_path, mode='read_json', filename=stats_path)
        else:
            with open(stats_path, "r", encoding="utf-8") as f:
                stats_json = json.load(f)

        # pull precomputed stats
        t_mean_k = float(_get_stat(stats_json, "2m_temperature", stat_type))
        wind_speed_mph = _get_stat(stats_json, "10m_wind_speed", stat_type)
        wind_dir_compass = _get_stat(stats_json, "10m_wind_compass", stat_type)
        p_mean_pa = float(_get_stat(stats_json, "mean_sea_level_pressure", stat_type))
        rh = float(_get_stat(stats_json, "relative_humidity", stat_type))

        temp_f = round((t_mean_k - 273.15) * 9 / 5 + 32) # Kelvin to Fahrenheit
        pressure_hpa = round(p_mean_pa / 100.0) # to hPa

        wind_speed_mph = round(float(wind_speed_mph))
        relative_humidity = round(rh)
        
        ts_utc = _parse_ts_from_path(stats_path)
        ts_local_str = utc_to_local_friendly(ts_utc, offset)
        stats_series.append((ts_local_str, temp_f, wind_speed_mph, wind_dir_compass, pressure_hpa, relative_humidity))

    return stats_series   


def ordinal_date(n: int) -> str:
    """Return an ordinal string like '1st', '2nd', '3rd', '4th'."""
    if 11 <= (n % 100) <= 13:
        return f"{n}th"
    last = n % 10
    if last == 1:
        return f"{n}st"
    elif last == 2:
        return f"{n}nd"
    elif last == 3:
        return f"{n}rd"
    else:
        return f"{n}th"
    

def utc_to_local_friendly(dt_utc: datetime, offset_hours: int) -> str:
    """
    Convert UTC timestamp string 'YYYY-MM-DD HH:MM' to a nice local format:
    e.g. 'Sunday 22nd of January, 2025 at 13:00'
    """
    dt_local = dt_utc + timedelta(hours=offset_hours)
    day_str = ordinal_date(dt_local.day)
    return dt_local.strftime(f"%A, {day_str} of %B, %Y at %H:%M")


def _get_stat(response_schema: dict[str,Any], key: str, stat: str = 'mean') -> float:
    """Return the mean value for key inside response_schema['weather_statistics'] or raise."""
    try:
        return response_schema['weather_statistics'][key][stat]
    except Exception as e:
        raise KeyError(f"Missing or malformed key in response_schema['weather_statistics']: {key}") from e


def _fmt_val(x, unit: Optional[str] = None) -> str:
    if x is None:
        return "NA" if unit is None else f"NA{unit}"
    s = f"{x}"
    return s if unit is None else f"{s} {unit}"


def _fmt_line(snap: tuple[str, float, float, str, float, float]) -> str:
    """
    snap tuple layout:
      (timestamp_str, temp_f, wind_speed_mh, wind_dir_compass, pressure_hpa, relative_humidity)
    """
    ts, temp_f, ws_kmh, wd_compass, p_hpa, rh_pct = snap
    return (f"- {ts} | {_fmt_val(temp_f, '°F')} | {_fmt_val(ws_kmh, 'mph')} @ {wd_compass} | "
            f"{_fmt_val(p_hpa, 'hPa')} | {_fmt_val(rh_pct, '%')} ")
    

def extract_complete_files_mcq(dir_path: str, file_index: dict[str, dict[datetime, Path]]) -> list[dict[str, str | datetime]]:
    re_mcq = MCQ_SCHEMA_RE_2 if 'no_cheat' in dir_path else MCQ_SCHEMA_RE
    is_db = False
    if os.path.isfile(dir_path):
        all_filenames = read_from_db(dir_path, mode='list_filenames') 
        is_db = True
    elif os.path.isdir(dir_path):
        all_filenames = os.listdir(dir_path)
    else:
        raise ValueError(f"dir_path is neither a file nor a directory: {dir_path}")
    
    mcq_files: list[str] = [fname for fname in all_filenames if re_mcq.match(fname)]
      
    offsets = [timedelta(hours=h) for h in [-12, 0, 12, 24]]  
    complete = []
    for mcq_file in mcq_files:
        m = re_mcq.match(mcq_file)
        region = m.group("region")
        utc_ts = parse_ts(m.group("ts"))
        utc_ts = round_to_nearest_hour(utc_ts)
        var = m.group("var")

        required_timestamps = [utc_ts + offset for offset in offsets]
        if all(ts in file_index[region] for ts in required_timestamps):
            try:
                if is_db: 
                    mcq_json = read_from_db(dir_path, mode='read_json', filename=mcq_file)
                else:
                    with open(os.path.join(dir_path, mcq_file), "r", encoding="utf-8") as f:
                        mcq_json = json.load(f)
                        
                if isinstance(mcq_json, str):
                    mcq_json = json.loads(clean_llm_json(mcq_json))
            except Exception as e:
                print(f"Error parsing file: {mcq_file}")
                print(f"Content: {mcq_json}")
                print(f"Error details: {e}")
                raise e

            region_name, offset = REGION_MAPPING[region]
            result = {
                "mcq_json": mcq_json,
                "utc_timestamp": utc_ts,
                "region": region,
                "variable": var,
                "local_ts": utc_to_local_friendly(utc_ts, offset),
                "fname": mcq_file,
            }
            if 'no_cheat' in dir_path:
                result["id"] = m.group("id")
            complete.append(result)

    # sort by timestamp
    complete.sort(key=lambda x: x["utc_timestamp"])
    return complete


def clean_llm_json(content: str) -> str:
    """Clean common LLM JSON formatting issues"""
    # Remove markdown fences
    if content.startswith("```"):
        content = content.split('\n', 1)[1]
        if content.rstrip().endswith("```"):
            content = content.rstrip()[:-3]
    
    # Remove all control characters except \n, \r, \t in string values
    # But remove them from key names
    lines = content.split('\n')
    cleaned_lines = []
    
    for line in lines:
        # Fix duplicate quotes: ""key" -> "key"
        line = re.sub(r'(\s+)""(\w+)":', r'\1"\2":', line)
        # Remove tabs from key names (before the colon)
        if '":' in line or '": ' in line:
            parts = line.split(':', 1)
            parts[0] = parts[0].replace('\t', '')
            line = ':'.join(parts)
        cleaned_lines.append(line)
    
    return '\n'.join(cleaned_lines)


def check_schema_gen(category_schema: dict[str, str]) -> bool:
    return (all(v in category_schema for v in ['temperature', 'pressure', 'wind', 'humidity']) 
            and any(v.lower() != 'none' for v in category_schema.values()))


def extract_complete_files_gen(dir_path: str, 
                               file_index: dict[str, dict[datetime, Path]]) -> list[dict[str, str | datetime]]:
    is_db = False
    if os.path.isfile(dir_path):
        all_filenames = read_from_db(dir_path, mode='list_filenames')
        is_db = True
    elif os.path.isdir(dir_path):
        all_filenames = os.listdir(dir_path)
    else:
        raise ValueError(f"dir_path is neither a file nor a directory: {dir_path}")
    
    schema_files: list[str] = [fname for fname in all_filenames if GEN_SCHEMA_RE.match(fname)]
    offsets = [timedelta(hours=h) for h in [-12, 0, 12, 24]] 
    complete = []
    #non_string_values, skipped_files = [], []
    for schema_file in schema_files:
        m = GEN_SCHEMA_RE.match(schema_file)
        region = m.group("region")
        utc_ts = parse_ts(m.group("ts"))
        utc_ts = round_to_nearest_hour(utc_ts)
        
        required_timestamps = [utc_ts + offset for offset in offsets]
        if all(ts in file_index[region] for ts in required_timestamps):  
            try: 
                if is_db:
                    category_schema = read_from_db(dir_path, mode='read_json', filename=schema_file)
                else:
                    with open(os.path.join(dir_path, schema_file), "r", encoding="utf-8") as f:
                        category_schema: dict[str, str | list[str]] = json.load(f)
                        
                if isinstance(category_schema, str):
                    category_schema = json.loads(clean_llm_json(category_schema))

            except Exception as e:
                print(f"Error parsing file: {schema_file}")
                print(f"Content: {category_schema}")
                print(f"Error details: {e}")
                raise e
            
            region_name, offset = REGION_MAPPING[region]
            if all(isinstance(v, str) for v in category_schema.values()):
                final_result = category_schema
            else:
                final_result: dict[str, str] = {}
                for key, value in category_schema.items():
                    if isinstance(value, dict):
                        # Combine with labels preserved
                        final_result[key] = ' '.join([f"{subkey}: {subvalue}" for subkey, subvalue in value.items()])
                    elif isinstance(value, list):
                        # Combine with labels preserved
                        final_result[key] = ' '.join(value)
                    else:
                        final_result[key] = value
            
            if check_schema_gen(final_result):
                result = {"category_schema": final_result,
                          "utc_timestamp": utc_ts,
                          "region": region,
                          "local_ts": utc_to_local_friendly(utc_ts, offset),
                          "fname": schema_file,
                }
                complete.append(result)
           
    # sort by timestamp
    complete.sort(key=lambda x: x["utc_timestamp"])

    return complete
