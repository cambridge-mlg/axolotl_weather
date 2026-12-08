import contextlib
import os, json
from dataclasses import dataclass
from typing import Optional, Union, Any

import torch

try:
    from safetensors.torch import save_file as safetensors_save_file
    _HAS_SAFETENSORS = True
except Exception:
    safetensors_save_file = None
    _HAS_SAFETENSORS = False

from transformers import (Gemma4ForConditionalGeneration,
                          PreTrainedTokenizerBase, PreTrainedConfig)
from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.loss.loss_utils import ForCausalLMLoss
from transformers.utils import can_return_tuple, TransformersKwargs, torch_compilable_check
from transformers.models.gemma4.modeling_gemma4 import (Gemma4CausalLMOutputWithPast,
                                                        Gemma4ModelOutputWithPast,
                                                        Gemma4AudioModelOutput,
                                                        create_causal_mask_mapping)
from transformers.masking_utils import create_masks_for_generate
from transformers.cache_utils import Cache
from transformers.generation import GenerationMixin
from transformers.processing_utils import Unpack


@dataclass
class WeatherModelOutputWithPast(Gemma4ModelOutputWithPast):
    r"""Contains pre-computed hidden-states (key and values in the self-attention blocks) that can be used (see
        `past_key_values` input) to speed up sequential decoding.
    weather_hidden_states (`torch.FloatTensor`, *optional*):
        A `torch.FloatTensor` of size `(batch_size, num_tokens, hidden_size)`.
        The weather_hidden_states of the model produced by the weather encoder.
    """
    weather_hidden_states: Optional[torch.FloatTensor] = None


@dataclass
class WeatherGemma4CausalLMOutputWithPast(Gemma4CausalLMOutputWithPast):
    r"""weather_hidden_states (`torch.FloatTensor`, *optional*):
        A `torch.FloatTensor` of size `(batch_size, num_tokens, hidden_size)`.
        The weather_hidden_states of the model produced by the weather encoder.
    """
    weather_hidden_states: Optional[torch.FloatTensor] = None


class WeatherWrapperGemma4(torch.nn.Module, GenerationMixin):
    """
    Wraps a Gemma 4 model and injects weather features at the `<PH>` placeholder tokens.

    Weather inputs are passed as `weather_values`, encoded by `encoder_class`, and scattered into the
    input embeddings at the placeholder positions. Everything else is delegated to the base model.

    Subclasses set:
        modality:      Name of the weather input (e.g. "latents"). The encoder is registered as
                       `{modality}_encoder`, which fixes its parameter names in checkpoints, and
                       `save_pretrained()` writes `{modality}_encoder.*` and `{modality}_wrapper_config.json`.
        encoder_class: `nn.Module` taking `hidden_dim` and mapping `weather_values` to
                       `(batch_size, num_tokens, hidden_dim)`.
    """
    modality: str
    encoder_class: type[torch.nn.Module]

    def __init__(self,
                 base_model: Gemma4ForConditionalGeneration,
                 tokenizer: PreTrainedTokenizerBase,
                 ):
        super().__init__()

        self.base_model = base_model
        setattr(self, self.encoder_name, self.encoder_class(base_model.config.text_config.hidden_size))

        self.ph_token_id = tokenizer.convert_tokens_to_ids("<PH>")
        assert self.ph_token_id is not None

        self.device = base_model.device
        self.generation_config = self.base_model.generation_config

    @property
    def encoder_name(self) -> str:
        return f"{self.modality}_encoder"

    @property
    def weather_encoder(self) -> torch.nn.Module:
        return getattr(self, self.encoder_name)

    def is_remote_code(self):
        # Called by GenerationMixin.generate()
        return True

    @contextlib.contextmanager
    def _optimize_model_for_decode(self):
        with self.base_model._optimize_model_for_decode():
            yield

    def get_input_embeddings(self):
        return self.base_model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.base_model.set_input_embeddings(value)

    def get_per_layer_input_embeddings(self):
        return self.base_model.get_per_layer_input_embeddings()

    def set_per_layer_input_embeddings(self, value):
        self.base_model.set_per_layer_input_embeddings(value)

    def get_audio_features(self, input_features: torch.Tensor,
        input_features_mask: torch.Tensor,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | Gemma4AudioModelOutput:
        return self.base_model.get_audio_features(input_features, input_features_mask, **kwargs)

    def get_image_features(
        self,
        pixel_values: torch.FloatTensor,
        image_position_ids: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ):
        r"""
        image_position_ids (`torch.LongTensor` of shape `(batch_size, max_patches, 2)`, *optional*):
            2D patch position coordinates from the image processor, with `(-1, -1)` indicating padding.
            Passed through to the vision encoder for positional embedding computation.
        """
        return self.base_model.get_image_features(pixel_values, image_position_ids, **kwargs)

    def get_video_features(
        self,
        pixel_values_videos: torch.FloatTensor,
        video_position_ids: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPooling:
        r"""
        video_position_ids (`torch.LongTensor` of shape `(batch_size, max_video_patches, 3)`, *optional*):
            Spatio-temporal patch position coordinates from the video processor, with `(-1, -1, -1)` indicating padding.
            Passed through to the vision encoder for positional embedding computation.
        """
        return self.base_model.get_video_features(pixel_values_videos, video_position_ids, **kwargs)

    def get_weather_features(self, weather_values: torch.FloatTensor) -> torch.FloatTensor:
        return self.weather_encoder(weather_values)

    def loss_function(
        self,
        logits,
        labels,
        vocab_size: int,
        num_items_in_batch: torch.Tensor | None = None,
        ignore_index: int = -100,
        shift_labels: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        return ForCausalLMLoss(logits, labels, vocab_size, num_items_in_batch, ignore_index, shift_labels, **kwargs)

    # Make modules available through conditional class for BC
    @property
    def config(self):
        return self.base_model.config

    @property
    def language_model(self):
        return self.base_model.model.language_model

    @property
    def vision_tower(self):
        return self.base_model.vision_tower

    @property
    def main_input_name(self):
        return self.base_model.main_input_name

    @property
    def _is_stateful(self):
        return self.base_model._is_stateful

    def enable_input_require_grads(self):
        self.base_model.enable_input_require_grads()

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        self.base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gradient_checkpointing_kwargs)

    def gradient_checkpointing_disable(self):
        self.base_model.gradient_checkpointing_disable()

    def get_placeholder_mask(
        self,
        input_ids: torch.LongTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
    ) -> tuple[torch.BoolTensor, torch.BoolTensor, torch.BoolTensor, torch.BoolTensor]:
        """
        Obtains image, weather, video and audio placeholder masks from `input_ids` or `inputs_embeds`.
        """
        token_ids = (self.config.image_token_id, self.ph_token_id,
                     self.config.video_token_id, self.config.audio_token_id)
        if input_ids is not None:
            return tuple(input_ids == token_id for token_id in token_ids)

        embed = self.get_input_embeddings()
        return tuple(
            (inputs_embeds == embed(torch.tensor(token_id, dtype=torch.long, device=inputs_embeds.device))).all(-1)
            for token_id in token_ids
        )

    @can_return_tuple
    def gemma_4_forward(
        self,
        input_ids: torch.LongTensor = None,
        pixel_values: torch.FloatTensor = None,
        weather_values: torch.FloatTensor = None,
        pixel_values_videos: torch.FloatTensor | None = None,
        input_features: torch.FloatTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        input_features_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        mm_token_type_ids: torch.LongTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        image_position_ids: torch.LongTensor | None = None,
        video_position_ids: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> WeatherModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        image_mask, weather_mask, video_mask, audio_mask = self.get_placeholder_mask(input_ids, inputs_embeds)
        multimodal_mask = image_mask | weather_mask | video_mask | audio_mask

        # Replace image id with PAD if the image token if OOV, to avoid index-errors
        llm_input_ids = None
        if inputs_embeds is None:
            llm_input_ids = input_ids.clone()
            llm_input_ids[multimodal_mask] = self.config.text_config.pad_token_id
            inputs_embeds = self.get_input_embeddings()(llm_input_ids)

        if self.config.get_text_config().hidden_size_per_layer_input:
            pad_embedding = self.language_model.embed_tokens.weight[self.config.text_config.pad_token_id, :]
            llm_inputs_embeds = torch.where(multimodal_mask[..., None], pad_embedding.view(1, 1, -1), inputs_embeds)
            per_layer_inputs = self.language_model.get_per_layer_inputs(llm_input_ids, llm_inputs_embeds)
        else:
            per_layer_inputs = None

        # Merge text and images
        if pixel_values is not None:
            image_features = self.get_image_features(pixel_values, image_position_ids, return_dict=True).pooler_output
            image_features = image_features.to(inputs_embeds.device, inputs_embeds.dtype)

            # Confirm the number of soft tokens from the vision tower matches the number of slots in the embeddings.
            n_image_tokens = image_mask.sum()
            image_mask = image_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
            torch_compilable_check(
                inputs_embeds[image_mask].numel() == image_features.numel(),
                f"Image features and image tokens do not match, tokens: {n_image_tokens}, features:"
                f" {image_features.shape[0]}",
            )

            inputs_embeds = inputs_embeds.masked_scatter(
                image_mask.to(inputs_embeds.device), image_features.to(inputs_embeds.device)
            )

        # Merge text and weather data
        if weather_values is not None:
            weather_features = self.get_weather_features(weather_values)
            weather_features = weather_features.to(inputs_embeds.device, inputs_embeds.dtype)

            n_weather_tokens = weather_mask.sum()
            weather_mask_expanded = weather_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
            torch_compilable_check(
                inputs_embeds[weather_mask_expanded].numel() == weather_features.numel(),
                f"{self.modality.capitalize()} features and placeholder tokens do not match, tokens: {n_weather_tokens}, features:"
                f" {weather_features.shape[0] * weather_features.shape[1]}",
            )

            inputs_embeds = inputs_embeds.masked_scatter(
                weather_mask_expanded.to(inputs_embeds.device), weather_features.to(inputs_embeds.device)
            )

        if pixel_values_videos is not None:
            video_features = self.get_video_features(
                pixel_values_videos, video_position_ids, return_dict=True
            ).pooler_output
            video_features = video_features.to(inputs_embeds.device, inputs_embeds.dtype)

            # Confirm the number of soft tokens from the vision tower matches the number of slots in the embeddings.
            n_video_tokens = video_mask.sum()
            video_mask = video_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
            torch_compilable_check(
                inputs_embeds[video_mask].numel() == video_features.numel(),
                f"Video features and video tokens do not match, tokens: {n_video_tokens}, features:"
                f" {video_features.shape[0]}",
            )

            inputs_embeds = inputs_embeds.masked_scatter(
                video_mask.to(inputs_embeds.device), video_features.to(inputs_embeds.device)
            )

        # Merge text and audio
        if input_features is not None and input_features_mask is not None:
            audio_output = self.get_audio_features(input_features, input_features_mask, return_dict=True)
            audio_features = audio_output.pooler_output
            audio_mask_from_encoder = audio_output.attention_mask  # True = valid

            # Strip padding tokens: only keep real (non-padding) audio soft tokens.
            # audio_mask_from_encoder is True for valid positions, False for padding tokens.
            # This mirrors the vision encoder's padding stripping (see Gemma4VisionEncoder.forward).
            audio_features = audio_features[audio_mask_from_encoder]

            n_audio_tokens = audio_mask.sum()
            audio_mask = audio_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
            torch_compilable_check(
                inputs_embeds[audio_mask].numel() == audio_features.numel(),
                f"Audio features and audio tokens do not match, tokens: {n_audio_tokens}, features:"
                f" {audio_features.shape[0] * audio_features.shape[1]}",
            )

            inputs_embeds = inputs_embeds.masked_scatter(
                audio_mask.to(inputs_embeds.device), audio_features.to(inputs_embeds.device)
            )

        # It may already have been prepared by, e.g., `generate`
        if position_ids is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.unsqueeze(0)

        if not isinstance(causal_mask_mapping := attention_mask, dict):
            if self.config.get_text_config().use_bidirectional_attention == "vision":
                # Larger Gemma 4 models use Gemma 3's bidirectional attention mask for vision inputs
                causal_mask_mapping = create_causal_mask_mapping(
                    self.config,
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    past_key_values=past_key_values,
                    position_ids=position_ids,
                    mm_token_type_ids=mm_token_type_ids,
                )
            else:
                # Smaller Gemma models use a conventional casual attention mask
                causal_mask_mapping = create_masks_for_generate(
                    self.config,
                    inputs_embeds,
                    attention_mask,
                    past_key_values,
                    position_ids,
                )

        outputs = self.language_model(
            per_layer_inputs=per_layer_inputs,
            attention_mask=causal_mask_mapping,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            return_dict=True,
            **kwargs,
        )

        return WeatherModelOutputWithPast(
            last_hidden_state=outputs.last_hidden_state,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_hidden_states=image_features if pixel_values is not None else None,
            weather_hidden_states=weather_features if weather_values is not None else None,
            audio_hidden_states=audio_features if input_features is not None else None,
        )

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        pixel_values: torch.FloatTensor = None,
        weather_values: torch.FloatTensor = None,
        pixel_values_videos: torch.FloatTensor | None = None,
        input_features: torch.FloatTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        input_features_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        image_position_ids: torch.LongTensor | None = None,
        video_position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        mm_token_type_ids: torch.LongTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> WeatherGemma4CausalLMOutputWithPast:
        r"""
        weather_values (`torch.FloatTensor`, *optional*):
            Weather inputs for `encoder_class`; their features replace the `<PH>` placeholder tokens.
        input_features_mask (`torch.FloatTensor]` of shape `(num_images, seq_length)`):
            The attention mask for the input audio.
        image_position_ids (`torch.LongTensor` of shape `(batch_size, max_patches, 2)`, *optional*):
            2D patch position coordinates from the image processor, with `(-1, -1)` indicating padding.
            Passed through to the vision encoder for positional embedding computation.
        video_position_ids (`torch.LongTensor` of shape `(num_videos, num_frames, max_patches, 2)`, *optional*):
            2D patch position coordinates from the video processor, with `(-1, -1)` indicating padding.
            Passed through to the vision encoder for positional embedding computation.
        """
        outputs = self.gemma_4_forward(
            input_ids=input_ids,
            pixel_values=pixel_values,
            weather_values=weather_values,
            pixel_values_videos=pixel_values_videos,
            input_features=input_features,
            attention_mask=attention_mask,
            input_features_mask=input_features_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            mm_token_type_ids=mm_token_type_ids,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            image_position_ids=image_position_ids,
            video_position_ids=video_position_ids,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        # Only compute necessary logits, and do not upcast them to float if we are not computing the loss
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.base_model.lm_head(hidden_states[:, slice_indices, :])
        if (final_logit_softcapping := self.config.get_text_config().final_logit_softcapping) is not None:
            logits = logits / final_logit_softcapping
            logits = torch.tanh(logits)
            logits = logits * final_logit_softcapping

        loss = None
        if labels is not None:
            loss = self.loss_function(logits, labels, self.config.get_text_config().vocab_size, **kwargs)

        return WeatherGemma4CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_hidden_states=outputs.image_hidden_states,
            weather_hidden_states=outputs.weather_hidden_states,
        )

    def prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values=None,
        inputs_embeds=None,
        position_ids=None,
        pixel_values=None,
        weather_values=None,
        pixel_values_videos=None,
        input_features=None,
        attention_mask=None,
        input_features_mask=None,
        token_type_ids=None,
        use_cache=True,
        logits_to_keep=None,
        labels=None,
        is_first_iteration=False,
        **kwargs,
    ):
        # Overwritten -- custom `position_ids` and `pixel_values` handling
        model_inputs = super().prepare_inputs_for_generation(
            input_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=use_cache,
            logits_to_keep=logits_to_keep,
            token_type_ids=token_type_ids,
            is_first_iteration=is_first_iteration,
            **kwargs,
        )

        # If we're in cached decoding stage, multimodal inputs are already cached and can be dropped
        if is_first_iteration or not use_cache:
            model_inputs["pixel_values"] = pixel_values
            model_inputs["weather_values"] = weather_values
            model_inputs["pixel_values_videos"] = pixel_values_videos
            model_inputs["input_features"] = input_features
            model_inputs["input_features_mask"] = input_features_mask
        else:
            # Don't pass to not apply bidirectional mask on top
            model_inputs["mm_token_type_ids"] = None

        return model_inputs

    @staticmethod
    def create_masks_for_generate(
        config: PreTrainedConfig,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None,
        past_key_values: Cache | None,
        position_ids: torch.Tensor | None,
        mm_token_type_ids: torch.Tensor | None = None,
        is_first_iteration: bool | None = False,
        **kwargs,
    ) -> dict:
        if getattr(config.get_text_config(), "use_bidirectional_attention", None) == "vision":
            # Larger Gemma 4 models use Gemma 3's bidirectional attention mask for vision inputs
            return create_causal_mask_mapping(
                config,
                inputs_embeds,
                attention_mask,
                past_key_values,
                position_ids,
                mm_token_type_ids,
                is_first_iteration=is_first_iteration,
                **{k: v for k, v in kwargs.items() if k != "pixel_values"},
            )
        else:
            # Smaller Gemma models use a conventional casual attention mask
            return create_masks_for_generate(
                config, inputs_embeds, attention_mask, past_key_values, position_ids, **kwargs
            )

    def save_pretrained(
        self,
        save_directory: Union[str, os.PathLike],
        safe_serialization: bool = True,
        max_shard_size: str = "4GB",
        tokenizer: Optional["PreTrainedTokenizerBase"] = None,
        **kwargs: Any,
    ) -> None:
        """Saves:
          1) underlying HF model (or PEFT adapter if base_model is a PEFTModel)
          2) weather encoder weights ({modality}_encoder.safetensors or .pt)
          3) a small {modality}_wrapper_config.json to reconstruct the wrapper later
          4) (optional) tokenizer files
        """
        os.makedirs(save_directory, exist_ok=True)

        # 1) Save the underlying model / adapter using HF semantics
        if not hasattr(self.base_model, "save_pretrained"):
            raise AttributeError(
                f"base_model of type {type(self.base_model)} has no save_pretrained(). "
                "Expected a HuggingFace PreTrainedModel or a PEFTModel."
            )

        self.base_model.save_pretrained(
            save_directory,
            safe_serialization=safe_serialization,
            max_shard_size=max_shard_size,
            **kwargs,
        )

        # 2) Save weather encoder weights
        encoder_state = {k: v.detach().cpu() for k, v in self.weather_encoder.state_dict().items()}

        if safe_serialization and _HAS_SAFETENSORS:
            safetensors_save_file(encoder_state, os.path.join(save_directory, f"{self.encoder_name}.safetensors"))
        else:
            torch.save(encoder_state, os.path.join(save_directory, f"{self.encoder_name}.pt"))

        # 3) Save wrapper metadata needed for reconstruction
        wrapper_cfg: dict[str, Any] = {
            "wrapper_class": self.__class__.__name__,
            f"{self.encoder_name}_class": self.weather_encoder.__class__.__name__,
            "ph_token_id": int(self.ph_token_id),
        }
        with open(os.path.join(save_directory, f"{self.modality}_wrapper_config.json"), "w") as f:
            json.dump(wrapper_cfg, f, indent=2)

        # 4) Optionally save tokenizer
        if tokenizer is not None:
            tokenizer.save_pretrained(save_directory)

    @classmethod
    def from_pretrained(
        cls,
        model_class,
        load_directory: Union[str, os.PathLike],
        tokenizer: "PreTrainedTokenizerBase",
        device: Optional[torch.device] = None,
        **model_kwargs: Any,
    ) -> "WeatherWrapperGemma4":
        """
        Convenience loader that reconstructs the wrapper from a directory created by save_pretrained().
        """
        # Load underlying model
        base_model = model_class.from_pretrained(load_directory, **model_kwargs)
        if device is not None:
            base_model = base_model.to(device)

        cfg_path = os.path.join(load_directory, f"{cls.modality}_wrapper_config.json")
        if not os.path.exists(cfg_path):
            raise FileNotFoundError(f"Missing {cfg_path}. Was this directory saved by {cls.__name__}.save_pretrained()?")

        wrapper = cls(
            base_model=base_model,
            tokenizer=tokenizer,
        )

        # Load weather encoder weights
        st_path = os.path.join(load_directory, f"{wrapper.encoder_name}.safetensors")
        pt_path = os.path.join(load_directory, f"{wrapper.encoder_name}.pt")

        if os.path.exists(st_path):
            from safetensors.torch import load_file as safetensors_load_file
            state = safetensors_load_file(st_path)
        elif os.path.exists(pt_path):
            state = torch.load(pt_path, map_location="cpu")
        else:
            raise FileNotFoundError(f"Missing {wrapper.encoder_name}.safetensors or {wrapper.encoder_name}.pt in {load_directory}")

        wrapper.weather_encoder.load_state_dict(state, strict=True)
        if device is not None:
            wrapper = wrapper.to(device)

        return wrapper
