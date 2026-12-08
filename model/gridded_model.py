from model.encoders import GriddedEncoder
from model.weather_wrapper import WeatherWrapperGemma4


class GriddedWrapperGemma4(WeatherWrapperGemma4):
    """Gemma 4 wrapper that injects gridded data (encoded by `GriddedEncoder`) at the `<PH>` tokens."""
    modality = "gridded"
    encoder_class = GriddedEncoder
