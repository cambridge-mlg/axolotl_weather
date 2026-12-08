import random
import numpy as np

import torch

from transformers import PreTrainedTokenizerBase
from transformers.feature_extraction_utils import BatchFeature

from utils.prompt_utils import (build_gemma_user_prompt_mcq, make_mcq, build_gemma_user_prompt_gen,
                                get_special_ids, get_chat_template_messages, build_judge_prompt_gemma4,
                                build_gemma_user_prompt_tf, make_tf, CATEGORY_OPTIONS_GEN)

"""
Data collator that allows weather forecast datasets to create mutiple choice questions (MCQ) or regression queries.
"""

class Collator:
    def __init__(
            self,
            task: str,
            config: str,
            tokenizer: PreTrainedTokenizerBase,
            max_length: int = 2048,
            is_training: bool = True,
            seed: int = 2025,
            gen_strategy: str = "random",
        ):
        self.task = task
        self.config = config
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.is_training = is_training
        self.special_ids = get_special_ids(tokenizer)
        self.placeholder_token = "<PH>"
        
        seed_split = seed if is_training else seed + 10
        self.rng = None if is_training else random.Random(seed_split)  
        self.gen_strategy = gen_strategy
        
    def __call__(self, batch: dict[str, str | dict[str, list[str]]]) -> tuple[BatchFeature, list[str], list[str]]:        
        list_prompts, list_ground_truths, list_fnames = [], [], []
        if self.config == 'latents_ft':
            aurora_latents = []
        elif self.config == 'gridded_ft':
            gridded_list = []
            
        for i, schema_dict in enumerate(batch):
            if self.task == "mcq_tf":
                # turn the mcq item into a True/False statement and answer
                statement, gt = make_tf(schema_dict["mcq_json"], rng=self.rng)

                # generate the base prompt
                user_prompt = build_gemma_user_prompt_tf(schema_dict,
                                                         statement,
                                                         self.config,
                                                         self.placeholder_token)
            elif self.task == "mcq":
                # generate shuffled multiple choice options and correct answer
                mcq_dict, gt = make_mcq(schema_dict["mcq_json"],
                                        shuffle=True, 
                                        rng=self.rng)
                
                # generate the base prompt
                user_prompt = build_gemma_user_prompt_mcq(schema_dict, 
                                                          mcq_dict, 
                                                          self.config, 
                                                          self.placeholder_token)
            elif self.task == "gen":
                if self.gen_strategy == "full" and not self.is_training:
                    valid_categories = [c for c in CATEGORY_OPTIONS_GEN if schema_dict['category_schema'][c].strip().lower() != 'none']
                    for category in valid_categories:
                        user_prompt, gt = build_gemma_user_prompt_gen(schema_dict, 
                                                                      self.config, 
                                                                      self.placeholder_token,
                                                                      category)
                        
                        list_prompts.append(user_prompt)
                        list_ground_truths.append(gt)
                        list_fnames.append(schema_dict['fname'])
                        if self.config == 'latents_ft':
                            aurora_latents.append(schema_dict["aurora_latents"])  
                        elif self.config == 'gridded_ft':
                            gridded_list.append(schema_dict["gridded_data"]) 
                            
                    continue # skip the rest of the loop since we've already processed all categories for this sample
                else:
                    user_prompt, gt = build_gemma_user_prompt_gen(schema_dict, 
                                                                  self.config, 
                                                                  self.placeholder_token,
                                                                  self.gen_strategy)
              
            # append the options to the prompt            
            list_prompts.append(user_prompt)
            list_ground_truths.append(gt)
            list_fnames.append(schema_dict['fname'])
            if self.config == 'latents_ft':
                aurora_latents.append(schema_dict["aurora_latents"])  
            elif self.config == 'gridded_ft':
                gridded_list.append(schema_dict["gridded_data"]) 
                
        if self.config == 'latents_ft':
            # Stack and convert with memory cleanup
            aurora_latents_np = np.stack(aurora_latents, axis=0)
            aurora_values = torch.tensor(aurora_latents_np, dtype=torch.float32)  # Break memory sharing
            del aurora_latents, aurora_latents_np
        elif self.config == 'gridded_ft':
            # Stack and convert with memory cleanup
            gridded_np = np.stack(gridded_list, axis=0)
            gridded_values = torch.tensor(gridded_np, dtype=torch.float32)  # Break memory sharing
            del gridded_list, gridded_np
        
        input_dict = self.compute_input_dict(list_prompts, list_ground_truths)
        
        if self.config  == 'latents_ft':
            input_dict["weather_values"] = aurora_values
        elif self.config == 'gridded_ft':
            input_dict["weather_values"] = gridded_values
        
        return input_dict, list_ground_truths, list_fnames, list_prompts

    
    def compute_input_dict(self, list_prompts: list[str], list_ground_truths: list[str]) -> dict[str, torch.Tensor]:
        no_weather_data_in = not self.is_training and self.task == "gen" and "no_weather" in self.config
        messages = [
            get_chat_template_messages(user_prompt, answer, for_generation=not self.is_training, task=self.task, no_weather_data=no_weather_data_in)
            for user_prompt, answer in zip(list_prompts, list_ground_truths)
        ]

        input_dict = self.tokenizer.apply_chat_template(
            messages,
            truncation=True,
            tokenize=True,
            return_dict=True,  
            return_tensors="pt",
            padding='longest',
            add_generation_prompt=(not self.is_training),
            max_length=self.max_length,
        )
                
        if self.is_training:
            labels = input_dict["input_ids"].clone()
            
            # ===== Build labels that supervise ONLY the assistant's answer tokens =====
            labels.fill_(-100)

            inp_ids = input_dict["input_ids"]
            inp_attn = input_dict["attention_mask"]
            
            if self.tokenizer.padding_side == "right":
                seq_len_attn = inp_attn.sum(-1)

            # Ensure these special ids exist and are in your special set
            start_id = self.special_ids[-2] # "<start_of_turn>" token id

            B_size = inp_ids.shape[0]
            for i in range(B_size):
                seq_ids = inp_ids[i].tolist()

                # Find the last <start_of_turn>
                last_start = -1
                for t in range(len(seq_ids) - 1, -1, -1):
                    if seq_ids[t] == start_id:
                        last_start = t
                        break
                if last_start == -1:
                    print(f"No <start_of_turn> in {seq_ids}")
                    print(f"Prompt[{i}]: {list_prompts[i]}")
                    print(f"Ground truth[{i}]: {list_ground_truths[i]}")
                    print(f"seq[{i}]: {seq_ids}")
                    raise ValueError("No <start_of_turn> token found in input sequence.")
                    
                if self.tokenizer.padding_side == "left":
                    end_idx = labels.size(1)
                else:
                    end_idx = seq_len_attn[i]
                
                labels[i, last_start+2:end_idx] = inp_ids[i, last_start+2:end_idx] # skip <start_of_turn> and 'model' tokens
                    
            input_dict["labels"] = labels
            input_dict["messages"] = messages

        return input_dict


class CollatorTFTest(Collator):
    """Collator for test-time True/False evaluation of forecast statements read
    from a CSV (see ``TFForecastTestDataset``).

    Identical to the ``mcq_tf`` evaluation path, except the statement comes from
    the dataset's ``tf_statement`` field (the forecast text) rather than being
    sampled from the MCQ schema. Every statement is labelled ground-truth
    ``"1"``, so the resulting accuracy equals the fraction of forecasts the
    model marks as 1 (matches) given the associated weather data.
    """

    def __init__(
            self,
            config: str,
            tokenizer: PreTrainedTokenizerBase,
            max_length: int = 4096,
        ):
        super().__init__("mcq_tf", config, tokenizer, max_length, is_training=False)

    def __call__(self, batch: dict[str, str | dict[str, list[str]]]) -> tuple[BatchFeature, list[str], list[str], list[str]]:
        list_prompts, list_ground_truths, list_fnames = [], [], []
        if self.config == 'latents_ft':
            aurora_latents = []
        elif self.config == 'gridded_ft':
            gridded_list = []

        for schema_dict in batch:
            user_prompt = build_gemma_user_prompt_tf(schema_dict,
                                                     schema_dict["tf_statement"],
                                                     self.config,
                                                     self.placeholder_token)
            list_prompts.append(user_prompt)
            list_ground_truths.append("1")
            list_fnames.append(schema_dict['fname'])
            if self.config == 'latents_ft':
                aurora_latents.append(schema_dict["aurora_latents"])
            elif self.config == 'gridded_ft':
                gridded_list.append(schema_dict["gridded_data"])

        if self.config == 'latents_ft':
            aurora_latents_np = np.stack(aurora_latents, axis=0)
            aurora_values = torch.tensor(aurora_latents_np, dtype=torch.float32)
            del aurora_latents, aurora_latents_np
        elif self.config == 'gridded_ft':
            gridded_np = np.stack(gridded_list, axis=0)
            gridded_values = torch.tensor(gridded_np, dtype=torch.float32)
            del gridded_list, gridded_np

        input_dict = self.compute_input_dict(list_prompts, list_ground_truths)

        if self.config == 'latents_ft':
            input_dict["weather_values"] = aurora_values
        elif self.config == 'gridded_ft':
            input_dict["weather_values"] = gridded_values

        return input_dict, list_ground_truths, list_fnames, list_prompts


class CollatorJudge(Collator):
    def __init__(
            self,
            tokenizer: PreTrainedTokenizerBase,
            max_length: int = 4096,
        ):
        super().__init__("llm_judge", "no_weather_0", tokenizer, max_length, is_training=False, gen_strategy="full")
        
        
    def __call__(self, batch: dict[str, str | dict[str, list[str]]]) -> tuple[BatchFeature, list[str], list[str]]:        
        list_prompts, list_ground_truths, list_fnames, list_categories = [], [], [], []
            
        for i, response_ans_dict in enumerate(batch):
            user_prompt, focus_variable = build_judge_prompt_gemma4(response_ans_dict['prediction'], response_ans_dict['ground_truth'])                
            list_prompts.append(user_prompt)
            list_ground_truths.append(response_ans_dict['ground_truth'])
            list_fnames.append(response_ans_dict['fname'])
            list_categories.append(focus_variable)                
        
        input_dict = self.compute_input_dict(list_prompts, list_ground_truths)
        
        return input_dict, list_ground_truths, list_fnames, list_prompts, list_categories