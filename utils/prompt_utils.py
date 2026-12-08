import json
import random
import re
from typing import Optional

from transformers import PreTrainedTokenizerBase

from utils.region_utils import LAT_LON, REGION_MAPPING
from utils.file_utils import extract_stats, _fmt_line


SYSTEM_PROMPT_MCQ = """You are a meteorological forecast analyst. Your task is to match weather data with the most accurate forecast statement from multiple choices.

CORE PRINCIPLES:
1. Focus on the IMMEDIATE forecast period (next 0-6 hours from current time)
2. Analyze all meteorological parameters together: temperature trends, wind patterns, humidity levels, and pressure changes
3. Output ONLY the letter (A, B, C, or D) WITHOUT providing any explanation
"""

SYSTEM_PROMPT_TF = """You are a meteorological forecast analyst. Your task is to decide whether a forecast statement accurately matches the weather data.

CORE PRINCIPLES:
1. Focus on the IMMEDIATE forecast period (next 0-6 hours from current time)
2. Analyze all meteorological parameters together: temperature trends, wind patterns, humidity levels, and pressure changes
3. Output ONLY 1 (if the statement matches the data) or 0 (if it does not) WITHOUT providing any explanation
"""

SYSTEM_PROMPT_GEN = """You are an expert meteorologist. Your task is to generate a near-term forecast for a weather variable (either temperature, pressure, humidity, or wind) for the specified date, time, and location, based on the supplied embedded weather data.

FORECAST RULES:
1. Length: The forecast must be descriptive, strictly between one and three sentences.
2. Numerical Data: You must include precise numerical data or numerical ranges with units derived from the weather data.
3. Trending Information: You should state any near-term trend of the variable over the next 6 hours.
4. Meteorological Cause: Where possible, provide a brief cause or explanation for the weather data and trend.
5. Output Format: Provide the forecast in the exact JSON structure requested.
"""

SYSTEM_PROMPT_GEN_NO_WEATHER_DATA = """You are an expert meteorologist. Your task is to generate a near-term forecast for a weather variable (either temperature, pressure, humidity, or wind) for the specified date, time, and location, based on your knowledge and expertise of the local climate and weather patterns of the area.

FORECAST RULES:
1. Length: The forecast must be descriptive, strictly between one and three sentences.
2. Numerical Data: You must include precise numerical data or numerical ranges with units based on your knowledge and expertise for this specific location and time.
3. Trending Information: You should state any near-term trend of the variable over the next 6 hours.
4. Output Format: Provide the forecast in the exact JSON structure requested.
"""

SYSTEM_PROMPT_JUDGE = """You are an expert meteorologist. Given two near-term weather forecast statements, your task is to score how well they capture the same essential meteorological information. In particular, you need to rate how similar and consistent the two statements are regarding the provided Focus Variable.

Key Principles:
- Focus on meteorological equivalence: Compare the content of the responses based upon the weather event details and characteristics rather than the exact times or locations described.
- Numerical comparability: Consider whether numerical values are similar and describe the same practical condition.
- Practical interpretation: Ask yourself: Would a meteorologist interpret these two statements as describing the same conditions? If yes, score high.
- Do not over-penalize minor differences: Variations in phrasing, relative versus absolute perspectives, or minor precision gaps should not lower scores if the essential meaning is consistent.
- Do not over-penalize based on the differences in length of one response versus the other. It is fine that one response is longer than the other as long as the two statements are consistent with each other.

Scoring Guidelines (1-7 Scale):
- 7 (Almost Identical): Responses describe the exact same phenomena with the same characteristics and numerical values. Practically identical forecast implications.
- 6 (Very Strong Alignment): Statements describe similar conditions with only slight differences. Same general trend or pattern, and numerical ranges overlap significantly.
- 5 (Strong Alignment): High alignment and consistency with comparable intensity (e.g., wind direction within a quadrant, temperature within 5 degrees). Practical forecast implications are very similar.
- 4 (Moderate Alignment): Statements share some common elements but differ in important details or magnitudes (e.g., wind direction off by a quadrant, temperature off by up to 10 degrees).
- 3 (Weak-Moderate Alignment): Partially overlapping information with notable gaps. Similar enough to be related but different enough to matter practically.
- 2 (Poor Alignment): Statements describe different aspects or characteristics. Different contexts, minimal practical overlap, or numerical differences are considerable (e.g., wind direction/strength considerably off, temperature difference beyond 15 degrees).
- 1 (No Alignment): Statements are inconsistent with each  other and describe completely different, unrelated, or contradictory weather phenomena (e.g., "gusty" vs "calm" winds, "surface high" vs "low pressure").
"""


DICT_SYSTEM_PROMPT = {
  "mcq": SYSTEM_PROMPT_MCQ,
  "mcq_entropy": SYSTEM_PROMPT_MCQ,
  "mcq_tf": SYSTEM_PROMPT_TF,
  "gen": SYSTEM_PROMPT_GEN,
  "gen_no_weather_data": SYSTEM_PROMPT_GEN_NO_WEATHER_DATA,
  "llm_judge": SYSTEM_PROMPT_JUDGE,
}

CATEGORY_OPTIONS_GEN = ['temperature', 'pressure', 'wind', 'humidity']


def get_special_ids(tokenizer: PreTrainedTokenizerBase) -> list[int]:
    """
    Collect special token ids to avoid supervising them.
    Supports both older Gemma (<start_of_turn>) and Gemma 4 (<|turn|>).
    """
    
    # Helper to safely fetch token IDs without crashing if they don't exist
    def safely_get_token_id(token_str: str):
        vocab = tokenizer.get_vocab()
        if token_str in vocab:
            return vocab[token_str]
        
        added_vocab = tokenizer.get_added_vocab() if hasattr(tokenizer, "get_added_vocab") else {}
        if token_str in added_vocab:
            return added_vocab[token_str]
            
        return None

    # Dynamically find the correct start and end tokens depending on the Gemma version
    start_turn_id = safely_get_token_id("<|turn>") or safely_get_token_id("<start_of_turn>")
    end_turn_id = safely_get_token_id("<turn|>") or safely_get_token_id("<end_of_turn>")
    # <turn|>\n<|turn>model\nA<turn|>
    # Build the list. Order matters because your Collator expects 
    # start_id at index -2 and end_id at index -1
    special_ids = [
        getattr(tokenizer, "pad_token_id", None),
        getattr(tokenizer, "bos_token_id", None),
        getattr(tokenizer, "eos_token_id", None),
        start_turn_id,
        end_turn_id
    ]

    # Filter out Nones
    return [tid for tid in special_ids if isinstance(tid, int)]
 

def make_mcq(response_schema: dict[str, list[str] | str], 
             shuffle: bool = True,
             rng: Optional[random.Random] = None,
             ) -> tuple[dict[str, str], str]:
    """
    Convert:
      {
        'incorrect_answers': [str, str, str],
        'correct_answer': str
      }
    into:
      ({'A': str, 'B': str, 'C': str, 'D': str}, correct_letter)

    Args:
      response_schema: dict with keys 'incorrect_answers' and 'correct_answer'
      shuffle: whether to randomize the placement
      rng: Random generator for deterministic shuffling
           (if None, falls back to global randomness)
    Returns:
      (mcq_dict, correct_letter)
    """
    incorrect_answers = response_schema["incorrect_answers"]
    correct = response_schema["correct_answer"].strip()

    # Compose and optionally shuffle
    options = list(incorrect_answers) + [correct]
    if shuffle:
        if rng is None:
            random.shuffle(options)
        else:
            rng.shuffle(options)

    # Map to A-D
    letters = ["A", "B", "C", "D"]
    mcq = {l: opt for l, opt in zip(letters, options)}
    
    # Find which letter holds the correct answer
    ground_truth = next(l for l, opt in mcq.items() if opt == correct)

    return mcq, ground_truth


def make_tf(response_schema: dict[str, list[str] | str],
            rng: Optional[random.Random] = None) -> tuple[str, str]:
    """
    Convert:
      {
        'incorrect_answers': [str, str, str],
        'correct_answer': str
      }
    into a True/False question by picking, with equal probability, either
    the correct answer (ground truth '1') or one of the incorrect
    answers chosen at random (ground truth '0').

    Args:
      response_schema: dict with keys 'incorrect_answers' and 'correct_answer'
      rng: Random generator for deterministic selection
           (if None, falls back to global randomness)

    Returns:
      (statement, ground_truth) where ground_truth is '1' or '0'
    """
    chooser = rng if rng is not None else random
    if chooser.random() < 0.5:
        statement = response_schema["correct_answer"].strip()
        ground_truth = "1"
    else:
        statement = chooser.choice(list(response_schema["incorrect_answers"])).strip()
        ground_truth = "0"

    return statement, ground_truth


def build_gemma_user_prompt_mcq(
    schema_dict: dict[str, str | dict[str, list[str]]],
    mcq: dict[str, str],
    config: str,
    ph_token: str = "<PH>"
) -> str:
    region = schema_dict["region"]
    region_name, offset = REGION_MAPPING[region]
    lat, lon = LAT_LON[region]
    
    letters = ["A", "B", "C", "D"]
    mcq_str = "\n".join(f"{l}) {mcq[l]}" for l in letters)
    
    # Build the 4 lines in offset order
    if "no_weather" in config:
        weather_data_block = ""
    elif "statistics" in config:
        stats_series = extract_stats(schema_dict)
        lines = []
        for snap in stats_series:
            lines.append(_fmt_line(snap))
        if lines:
            weather_data_block = "Weather Data:\nFormat: - Local timestamp | Temperature | Wind | Pressure | Humidity\n" + "\n".join([lines[0]] + lines[2:]) + "\n\n"
            weather_data_block += f"CRITICAL ANALYSIS:\n- Current condition at {schema_dict['local_ts']}: {lines[1]}\n"
        else:
            weather_data_block = ""
    elif config in ["latents_ft", "gridded_ft"]:
        num_tokens = 256 if config == "latents_ft" else 5        
        aurora_seq = " ".join([ph_token] * num_tokens)
        weather_data_block = (
                            f"<start_of_weather_data>\n"
                            f"{aurora_seq}\n"
                            f"<end_of_weather_data>\n"
                        )  
    else:
        raise ValueError(f"Unknown data type: {config}")
        
    weather_data_block += f"- Variable focus: {schema_dict['variable']}"

    user_prompt = f"""TASK: Select the single best forecast statement matching the weather data.

REGION: {region_name}
LOCATION (lat, lon): ({lat:.2f}, {lon:.2f})
CURRENT LOCAL TIME: {schema_dict["local_ts"]}

{weather_data_block}

MULTIPLE-CHOICE OPTIONS:
{mcq_str}

OUTPUT ONLY the letter (A, B, C, D):"""

    return user_prompt


def build_gemma_user_prompt_tf(
    schema_dict: dict[str, str | dict[str, list[str]]],
    statement: str,
    config: str,
    ph_token: str = "<PH>",
) -> str:
    region = schema_dict["region"]
    region_name, offset = REGION_MAPPING[region]
    lat, lon = LAT_LON[region]

    # Build the 4 lines in offset order
    if "no_weather" in config:
        weather_data_block = ""
    elif "statistics" in config:
        stats_series = extract_stats(schema_dict)
        lines = []
        for snap in stats_series:
            lines.append(_fmt_line(snap))
        if lines:
            weather_data_block = "Weather Data:\nFormat: - Local timestamp | Temperature | Wind | Pressure | Humidity " + "\n".join([lines[0]] + lines[2:]) + "\n\n"
            weather_data_block += f"CRITICAL ANALYSIS:\n- Current condition at {schema_dict['local_ts']}: {lines[1]}\n"
        else:
            weather_data_block = ""
    elif config in ["latents_ft", "gridded_ft"]:
        num_tokens = 256 if config == "latents_ft" else 5
        aurora_seq = " ".join([ph_token] * num_tokens)
        weather_data_block = (
                            f"<start_of_weather_data>\n"
                            f"{aurora_seq}\n"
                            f"<end_of_weather_data>\n"
                        )
    else:
        raise ValueError(f"Unknown data type: {config}")

    weather_data_block += f"- Variable focus: {schema_dict['variable']}"

    user_prompt = f"""TASK: Decide whether the forecast statement accurately matches the weather data.

REGION: {region_name}
LOCATION (lat, lon): ({lat:.2f}, {lon:.2f})
CURRENT LOCAL TIME: {schema_dict["local_ts"]}

{weather_data_block}

FORECAST STATEMENT:
{statement}

OUTPUT ONLY 1 (matches) or 0 (does not match):"""

    return user_prompt
  

def build_gemma_user_prompt_gen(
    schema_dict: dict[str, str | dict[str, list[str]]],
    config: str,
    ph_token: str = "<PH>",
    gen_strategy: str = "random",
) -> tuple[str, str]:
    region = schema_dict["region"]
    region_name, offset = REGION_MAPPING[region]
    lat, lon = LAT_LON[region]
    
    if gen_strategy == "random" or gen_strategy == "full":
        valid_categories = [c for c in CATEGORY_OPTIONS_GEN if schema_dict['category_schema'][c].strip().lower() != 'none']
        category = random.choice(valid_categories)
    else:
        category = gen_strategy
        
    if "no_weather" in config:
        weather_data_block = ""
        
    elif "statistics" in config:
        stats_series = extract_stats(schema_dict)
        lines = [_fmt_line(snap) for snap in stats_series]
        if lines:
            weather_data_block = (
                f"<era5_stats>\n"
                f"  <format>Local timestamp | Temperature | Wind | Pressure | Humidity</format>\n"
                f"  <series>\n" + "\n".join([lines[0]] + lines[2:]) + "\n  </series>\n"
                f"  <current_condition timestamp=\"{schema_dict['local_ts']}\">{lines[1]}</current_condition>\n"
                f"</era5_stats>"
            )
        else:
            weather_data_block = "<era5_stats>none</era5_stats>"
            
    elif config in ["latents_ft", "gridded_ft"]:
        num_tokens = 256 if config == "latents_ft" else 5
        aurora_seq = " ".join([ph_token] * num_tokens)
        grounding_text = "The following block contains a continuous vector projection representing atmospheric state variables for the specified region and time."
        
        weather_data_block = (
            f"<semantic_context>{grounding_text}</semantic_context>\n"
            f"<aurora_latents>\n{aurora_seq}\n</aurora_latents>"
        )  
    else:
        raise ValueError(f"Unknown data type: {config}")
    
    weather_data_block_final = "" if "no_weather" in config else f"<weather_data>\n  {weather_data_block}\n</weather_data>"
    
    user_prompt = f"""<request>
  <task>Generate a near-term forecast for the specified weather variable at the specified date, time, and location using the supplied weather data.</task>
  <variable>{category}</variable>
  <location>
    <region>{region_name}</region>
    <coordinates lat="{lat:.2f}" lon="{lon:.2f}" />
  </location> 
  <date_and_time>{schema_dict["local_ts"]}</date_and_time>
  {weather_data_block_final}
</request>

Generate the forecast following the system rules and format the output as the following JSON object:
{{
  "variable": "{category}",
  "forecast": "[Your forecast text here]"
}}"""

    
    # Format the Ground Truth into JSON
    raw_forecast_text = schema_dict['category_schema'][category]

    target_dict = {
        "variable": category,
        "forecast": raw_forecast_text.strip()
    }
    target_json = json.dumps(target_dict, indent=2)

    return user_prompt, target_json


def _parse_forecast_json(forecast_str: str) -> dict:
    try:
        return json.loads(forecast_str)
    except json.JSONDecodeError:
        # Model-generated text may be malformed (unescaped quotes, newlines, or truncated output).
        # Fall back to regex against the known {"variable": ..., "forecast": ...} schema.
        variable_match = re.search(r'"variable"\s*:\s*"([^"]+)"', forecast_str)
        # Capture everything after "forecast": " and strip trailing closing chars for truncated strings.
        forecast_match = re.search(r'"forecast"\s*:\s*"(.*)', forecast_str, re.DOTALL)
        if variable_match and forecast_match:
            forecast_text = forecast_match.group(1).rstrip('"\n }')
            return {"variable": variable_match.group(1), "forecast": forecast_text}
        raise


def build_judge_prompt_gemma4(forecast_1: str | dict, forecast_2: str | dict) -> tuple[str, str]:
    json_forecast_1 = _parse_forecast_json(forecast_1) if isinstance(forecast_1, str) else forecast_1
    json_forecast_2 = _parse_forecast_json(forecast_2) if isinstance(forecast_2, str) else forecast_2

    assert json_forecast_1["variable"] == json_forecast_2["variable"], "Focus variable mismatch between the two responses"
    focus_variable = json_forecast_1["variable"]
    forecast_text_1 = json_forecast_1["forecast"]
    forecast_text_2 = json_forecast_2["forecast"]
    user_prompt = f"""Evaluate the consistency of the following two forecast statements based on this specific variable:
<focus_variable>{focus_variable}</focus_variable>

<statement_1>
{forecast_text_1}
</statement_1>

<statement_2>
{forecast_text_2}
</statement_2>

Follow the system rules and format the output as the following JSON object:
{{
"score": [Integer between 1 and 7],
"reasoning": "[Provide a 1-2 sentence technical summary]"
}}
"""

    return user_prompt, focus_variable

 
def get_chat_template_messages(user_prompt: str, 
                               answer: str | list[float] | float, 
                               for_generation: bool = False,
                               task: str = "mcq",
                               no_weather_data: bool = False) -> list[dict[str, str | list[dict[str, str]]]]:
    task_in = "gen_no_weather_data" if no_weather_data else task
    chat = [
        {
            "role": "system",
            "content": [
                {"type": "text", "text": DICT_SYSTEM_PROMPT[task_in]}
            ]
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": user_prompt}
            ]
        },
    ]
    if for_generation:
        return chat
    else:
        chat.append({
            "role": "assistant",
            "content": [
                {"type": "text", "text": ",".join(str(int(x)) for x in answer) if isinstance(answer, list) else answer}
            ]
        })
        
    return chat
