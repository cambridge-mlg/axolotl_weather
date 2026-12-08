from model.encoders import LatentsEncoder
from model.weather_wrapper import WeatherWrapperGemma4


class LatentsWrapperGemma4(WeatherWrapperGemma4):
    """Gemma 4 wrapper that injects Aurora latents (encoded by `LatentsEncoder`) at the `<PH>` tokens."""
    modality = "latents"
    encoder_class = LatentsEncoder
