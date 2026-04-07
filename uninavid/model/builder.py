#    Copyright 2023 Haotian Liu
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.


import os
import warnings
import shutil
import json

from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig, BitsAndBytesConfig
import torch
from uninavid.model import *
from uninavid.constants import DEFAULT_IMAGE_PATCH_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN


def _get_adapter_base_model_path(model_path, model_base=None):
    """Infer base-model path from a PEFT adapter directory when possible."""
    if model_base is not None:
        return model_base

    adapter_cfg_path = os.path.join(model_path, "adapter_config.json")
    if not os.path.exists(adapter_cfg_path):
        return None

    with open(adapter_cfg_path, "r", encoding="utf-8") as f:
        adapter_cfg = json.load(f)
    return adapter_cfg.get("base_model_name_or_path", None)


def _is_peft_adapter_dir(model_path):
    return os.path.exists(os.path.join(model_path, "adapter_config.json"))


def _is_vid_model_path(model_path):
    cfg_path = os.path.join(model_path, "config.json")
    if not os.path.exists(cfg_path):
        return False

    try:
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    except Exception:
        return False

    architectures = cfg.get("architectures", [])
    if "LlavaLlamaAttForCausalLM" in architectures:
        return True
    return bool(cfg.get("use_mm_proj", False))


def load_pretrained_model(model_path, model_base, model_name, load_8bit=False, load_4bit=False, device_map="auto", device="cuda"):
    kwargs = {"device_map": device_map}
    adapter_base = _get_adapter_base_model_path(model_path, model_base)
    is_adapter = _is_peft_adapter_dir(model_path)
    is_vid_model = (
        'vid' in model_name.lower()
        or _is_vid_model_path(model_path)
        or (adapter_base is not None and _is_vid_model_path(adapter_base))
    )

    if load_8bit:
        kwargs['load_in_8bit'] = True
    elif load_4bit:
        kwargs['load_in_4bit'] = True
        kwargs['quantization_config'] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type='nf4'
        )
    else:
        kwargs['torch_dtype'] = torch.float16

    if is_vid_model:
        # Load LLaMA-VID model
        if is_adapter:
            from peft import PeftModel

            if adapter_base is None:
                raise ValueError(
                    f"LoRA adapter found at {model_path}, but no base model path was provided "
                    "and adapter_config.json does not contain base_model_name_or_path."
                )

            print('Loading Uni-NaVid base model...')
            tokenizer = AutoTokenizer.from_pretrained(adapter_base, use_fast=False)
            cfg_pretrained = AutoConfig.from_pretrained(adapter_base)
            model = LlavaLlamaAttForCausalLM.from_pretrained(
                adapter_base,
                low_cpu_mem_usage=True,
                config=cfg_pretrained,
                **kwargs,
            )

            print(f"Loading LoRA weights from {model_path}")
            model = PeftModel.from_pretrained(model, model_path)
            print("Merging weights")
            model = model.merge_and_unload()
            print('Convert to FP16...')
            model.to(torch.float16)
        elif model_base is not None:
            # this may be mm projector only
            print('Loading LLaVA from base model...')
            tokenizer = AutoTokenizer.from_pretrained(model_base, use_fast=False)
            cfg_pretrained = AutoConfig.from_pretrained(model_path)
            model = LlavaLlamaAttForCausalLM.from_pretrained(model_base, low_cpu_mem_usage=True, config=cfg_pretrained, **kwargs)

            mm_projector_weights = torch.load(os.path.join(model_path, 'mm_projector.bin'), map_location='cpu')
            mm_projector_weights = {k: v.to(torch.float16) for k, v in mm_projector_weights.items()}
            model.load_state_dict(mm_projector_weights, strict=False)
        else:
            tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
            model = LlavaLlamaAttForCausalLM.from_pretrained(model_path, low_cpu_mem_usage=True, **kwargs)

    else:
        print('c')
        # Load language model
        if is_adapter or model_base is not None:
            # PEFT model
            from peft import PeftModel
            if adapter_base is None:
                raise ValueError(
                    f"LoRA adapter found at {model_path}, but no base model path was provided "
                    "and adapter_config.json does not contain base_model_name_or_path."
                )
            tokenizer = AutoTokenizer.from_pretrained(adapter_base, use_fast=False)
            model = AutoModelForCausalLM.from_pretrained(
                adapter_base,
                low_cpu_mem_usage=True,
                **kwargs,
            )
            print(f"Loading LoRA weights from {model_path}")
            model = PeftModel.from_pretrained(model, model_path)
            print(f"Merging weights")
            model = model.merge_and_unload()
            print('Convert to FP16...')
            model.to(torch.float16)
        else:
            use_fast = False
            if 'mpt' in model_name.lower():
                tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
                model = AutoModelForCausalLM.from_pretrained(model_path, low_cpu_mem_usage=True, trust_remote_code=True, **kwargs)
            else:
                tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
                model = AutoModelForCausalLM.from_pretrained(model_path, low_cpu_mem_usage=True, **kwargs)

    image_processor = None

    if is_vid_model:
        mm_use_im_start_end = getattr(model.config, "mm_use_im_start_end", False)
        mm_use_im_patch_token = getattr(model.config, "mm_use_im_patch_token", True)
        if mm_use_im_patch_token:
            tokenizer.add_tokens([DEFAULT_IMAGE_PATCH_TOKEN], special_tokens=True)
        if mm_use_im_start_end:
            tokenizer.add_tokens([DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True)
        model.resize_token_embeddings(len(tokenizer))

        vision_tower = model.get_vision_tower()
        
        
        if not vision_tower.is_loaded:
            vision_tower.load_model()
        vision_tower.to(device=device, dtype=torch.float16)
        image_processor = vision_tower.image_processor
                
        
        # initialize attention modules
        model.config.model_path = model_path

    if hasattr(model.config, "max_sequence_length"):
        context_len = model.config.max_sequence_length
    else:
        context_len = 2048

    return tokenizer, model, image_processor, context_len
