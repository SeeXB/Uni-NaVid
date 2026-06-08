"""
RL policy wrapper around Uni-NaVid / VLMN.

Supports two fine-tuning modes (controlled by config):
  1. LoRA    – add LoRA adapters via PEFT; freeze everything else.
  2. Last-N  – unfreeze the last N LLM transformer blocks + lm_head.

Also adds a lightweight scalar value head (MLP on the last hidden state of
the generation prefix) for the PPO critic.

The forward pass returns:
  * ``action_logprobs``  – sum of token log-probs for the generated action
  * ``entropy``          – mean token entropy of the generated sequence
  * ``value``            – V(s) from the value head
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

logger = logging.getLogger(__name__)
from typing import Any, Dict, List, Optional, Sequence, Tuple
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from transformers import LogitsProcessor

# File: navid_ws/Uni-NaVid/rl/models/rl_policy.py
# parents[0]=models  parents[1]=rl  parents[2]=Uni-NaVid  parents[3]=navid_ws
_RL_ROOT = Path(__file__).resolve().parents[1]      # navid_ws/Uni-NaVid/rl
_UNINAVID_ROOT = Path(__file__).resolve().parents[2]  # navid_ws/Uni-NaVid
_NAVID_WS = Path(__file__).resolve().parents[3]     # navid_ws
for _p in (_RL_ROOT, _UNINAVID_ROOT, _NAVID_WS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from uninavid.mm_utils import get_model_name_from_path, tokenizer_image_token, KeywordsStoppingCriteria  # type: ignore
from uninavid.model.builder import load_pretrained_model                         # type: ignore
from uninavid.constants import (                                                  # type: ignore
    IMAGE_TOKEN_INDEX,
    DEFAULT_IMAGE_TOKEN,
    DEFAULT_IM_START_TOKEN,
    DEFAULT_IM_END_TOKEN,
    VIDEO_START_SPECIAL_TOKEN,
    VIDEO_END_SPECIAL_TOKEN,
    IMAGE_START_TOKEN,
    IMAGE_END_TOKEN,
    NAVIGATION_SPECIAL_TOKEN,
    IAMGE_SEPARATOR,
)
from uninavid.conversation import conv_templates, SeparatorStyle                 # type: ignore


# ---- Action vocabulary (mirrors agent_uninavid.extract_result) -------
ACTION_TOKENS = {
    "stop": 0,
    "forward": 1,
    "left": 2,
    "right": 3,
}
ACTION_TEXT = {0: "stop", 1: "forward", 2: "left", 3: "right"}
EOS_CHUNK_TOKEN = "<eos>"

# Prompt template — must match agent_uninavid.py exactly
PROMPT_TEMPLATE = (
    "Imagine you are a robot programmed for navigation tasks. "
    "You have been given a video of historical observations and an image of "
    "the current observation <image>. "
    "Your assigned task is: '{}'. "
    "Analyze this series of images to determine your next four actions. "
    "The predicted action should be one of the following: "
    "forward, left, right, or stop."
)
# Use the full 4-action prediction from the base navigation prompt so rollout,
# pending-action bookkeeping, and PPO replay all share the same chunk size.
CHUNK_SIZE = 4


class ActionWordLogitsProcessor(LogitsProcessor):
    """Constrain generation to single-token action words, then EOS."""

    def __init__(
        self,
        action_token_ids: List[int],
        chunk_size: int,
        input_token_len: int,
        eos_token_id: Optional[int],
    ) -> None:
        super().__init__()
        self.action_token_ids = [int(tok_id) for tok_id in action_token_ids]
        self.chunk_size = int(chunk_size)
        self.input_token_len = int(input_token_len)
        self.eos_token_id = int(eos_token_id) if eos_token_id is not None else None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        for b in range(input_ids.shape[0]):
            generated = input_ids[b, self.input_token_len:].tolist()
            if len(generated) < self.chunk_size:
                allowed = set(self.action_token_ids)
            elif len(generated) == self.chunk_size:
                if self.eos_token_id is None:
                    raise RuntimeError(
                        "[ActionWordLogitsProcessor] Missing EOS token id after generating "
                        f"{self.chunk_size} action tokens."
                    )
                allowed = {self.eos_token_id}
            elif self.eos_token_id is not None:
                allowed = {self.eos_token_id}
            else:
                raise RuntimeError(
                    "[ActionWordLogitsProcessor] Generated beyond chunk_size and no EOS token available."
                )

            mask = torch.full_like(scores[b], float("-inf"))
            allowed_ids = torch.tensor(list(allowed), dtype=torch.long, device=scores.device)
            mask[allowed_ids] = 0.0
            scores[b] = scores[b] + mask

        return scores


class ValueHead(nn.Module):
    """Lightweight MLP: hidden_size → 1."""

    def __init__(self, hidden_size: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 4, 1),
        )
        # Zero-init the final layer → values start near 0
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, hidden) → (B,)
        return self.net(x).squeeze(-1)


class UniNaVIDRLPolicy(nn.Module):
    """RL policy wrapping a Uni-NaVid / VLMN model.

    Parameters
    ----------
    model_path : str
        Path to the pretrained checkpoint (or LoRA adapter directory).
    model_base : str or None
        Base model path for LoRA adapters (pass None for merged models).
    conv_mode : str
        Conversation template key (default "vicuna_v1").
    finetune_mode : str
        "lora" or "last_n_layers".
    lora_rank : int
        LoRA rank (used when finetune_mode="lora").
    lora_alpha : float
        LoRA alpha (scaling).
    lora_dropout : float
        LoRA dropout.
    lora_target_modules : list[str]
        LLM sub-module names to apply LoRA to.  Defaults to the standard
        Vicuna/LLaMA Q/V projection names.
    num_unfreeze_layers : int
        Number of terminal transformer layers to unfreeze when
        finetune_mode="last_n_layers".
    value_head_dropout : float
        Dropout in the value MLP.
    device : str or torch.device
    dtype : torch.dtype
    """

    def __init__(
        self,
        model_path: str,
        model_base: Optional[str] = None,
        conv_mode: str = "vicuna_v1",
        finetune_mode: str = "lora",         # "lora" | "last_n_layers"
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.05,
        lora_target_modules: Optional[List[str]] = None,
        num_unfreeze_layers: int = 4,         # used when mode="last_n_layers"
        value_head_dropout: float = 0.0,
        sampling_temperature: float = 0.2,
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
        inference_devices: Optional[List[str]] = None,  # e.g. ["cuda:0","cuda:1","cuda:2"]
    ) -> None:
        super().__init__()
        self.conv_mode = conv_mode
        self.device_str = device
        self.dtype = dtype
        self.sampling_temperature = max(float(sampling_temperature), 1.0e-6)

        # Store for inference model creation (multi-GPU rollout)
        self._model_path = model_path
        self._model_base = model_base
        self._lora_rank = lora_rank
        self._lora_alpha = lora_alpha
        self._lora_dropout = lora_dropout
        self._lora_target_modules = lora_target_modules

        # ---------- Load base model ---------------------------------------
        print(f"[NavRLPolicy] Loading model from {model_path} ...")
        model_name = get_model_name_from_path(model_path)
        # device_map must pin the model to a single GPU; 'auto' would shard
        # the 7B model across all CUDA_VISIBLE_DEVICES, causing tensor-device
        # mismatches when images land on a different GPU than the LLM layers.
        self.tokenizer, self.model, self.image_processor, _ctx_len = (
            load_pretrained_model(
                model_path,
                model_base,
                model_name,
                device_map={"":  device},
            )
        )
        self.model.to(device=device, dtype=dtype)
        self.model.config.run_type = "train"

        # ---------- Freeze everything first -------------------------------
        for p in self.model.parameters():
            p.requires_grad_(False)

        # ---------- Apply fine-tuning strategy ----------------------------
        self.finetune_mode = finetune_mode
        if finetune_mode == "lora":
            self._apply_lora(
                rank=lora_rank,
                alpha=lora_alpha,
                dropout=lora_dropout,
                target_modules=lora_target_modules,
            )
        elif finetune_mode == "last_n_layers":
            self._unfreeze_last_n(num_unfreeze_layers)
        else:
            raise ValueError(f"Unknown finetune_mode: {finetune_mode!r}")

        # ---------- Gradient checkpointing --------------------------------
        # Saves ~40% VRAM by recomputing activations during backward instead
        # of storing them.  PEFT requires enable_input_require_grads() first
        # so that LoRA adapter hooks receive gradient signals correctly.
        self.model.enable_input_require_grads()
        self.model.gradient_checkpointing_enable()
        print("[NavRLPolicy] Gradient checkpointing enabled.")

        # ---------- Value head --------------------------------------------
        hidden_size = self.model.config.hidden_size
        self.hidden_size = int(hidden_size)
        self.value_head = ValueHead(hidden_size, value_head_dropout).to(
            device=device, dtype=torch.float32  # keep critic in fp32 for stability
        )

        # Special tokens stored on CPU so they can be moved to any rollout device.
        self._tok_video_start  = self.tokenizer(VIDEO_START_SPECIAL_TOKEN,  return_tensors="pt", add_special_tokens=False).input_ids[0]
        self._tok_video_end    = self.tokenizer(VIDEO_END_SPECIAL_TOKEN,    return_tensors="pt", add_special_tokens=False).input_ids[0]
        self._tok_image_start  = self.tokenizer(IMAGE_START_TOKEN,          return_tensors="pt", add_special_tokens=False).input_ids[0]
        self._tok_image_end    = self.tokenizer(IMAGE_END_TOKEN,            return_tensors="pt", add_special_tokens=False).input_ids[0]
        self._tok_nav_special  = self.tokenizer(NAVIGATION_SPECIAL_TOKEN,   return_tensors="pt", add_special_tokens=False).input_ids[0]
        self._tok_image_sep    = self.tokenizer(IAMGE_SEPARATOR,            return_tensors="pt", add_special_tokens=False).input_ids[0]

        # Action vocabulary is constrained to single-token action words.
        self._action_token_ids: List[int] = []
        self._action_token_id_to_word: Dict[int, str] = {}
        for word in ACTION_TOKENS:
            tok_ids = self._tok_action_word(word).tolist()
            if len(tok_ids) != 1:
                raise RuntimeError(
                    "[NavRLPolicy] Expected single-token action word "
                    f"{word!r}, got token ids {tok_ids}"
                )
            tok_id = int(tok_ids[0])
            self._action_token_ids.append(tok_id)
            self._action_token_id_to_word[tok_id] = word
        self._allowed_action_token_ids: List[int] = [int(tok_id) for tok_id in self._action_token_ids]

        # Per-env state: RGB list for the next rollout generate() call and
        # pending chunk metadata, keyed by env_id. Supports num_envs > 1 for
        # vectorised rollout collection.
        self._rgb_history: Dict[int, List[np.ndarray]] = defaultdict(list)
        self._online_obs_rgb_history: Dict[int, List[np.ndarray]] = defaultdict(list)
        self._pending_chunk: Dict[int, List] = defaultdict(list)
        self._current_rollout_logprob_source: str = "unknown"

        # Rollout models: index 0 = self.model (GPU 0, also used for PPO update).
        # Additional entries are inference-only copies on GPU 1, GPU 2, …
        self._rollout_models: List = [self.model]
        self._rollout_devices: List[str] = [device]
        if inference_devices:
            for dev in inference_devices:
                if dev == device:
                    continue  # GPU 0 already covered
                print(f"[NavRLPolicy] Loading inference model on {dev} ...")
                self._rollout_models.append(self._load_rollout_model(dev, dtype))
                self._rollout_devices.append(dev)
            print(f"[NavRLPolicy] {len(self._rollout_models)} rollout model(s) on "
                  f"{self._rollout_devices}")

        print(f"[NavRLPolicy] Trainable parameters: {self._count_trainable():,}")
        self._warmup_rollout_models()

    # ------------------------------------------------------------------
    # 4-action chunk helpers
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _warmup_rollout_models(self) -> None:
        """Run a dummy forward pass on every rollout model to fully initialise
        CUDA kernels before the first real rollout step.

        Without this, the very first ``generate()`` call produces garbage
        (e.g. 'stop stop stop stop') because GPU memory allocation is lazy
        and the model hasn't finished warming up. This is a one-time cost
        at startup (~2s per model) and completely avoids the degenerate first
        episode.
        """
        logger.info("[NavRLPolicy] Warming up rollout models …")
        dummy_text = "hello"
        dummy_ids = self.tokenizer(
            dummy_text, return_tensors="pt", add_special_tokens=False
        ).input_ids  # shape (1, N) on CPU

        for idx, (rm, dev) in enumerate(zip(self._rollout_models,
                                            self._rollout_devices)):
            rm.eval()
            ids = dummy_ids.to(dev)
            try:
                _ = rm.generate(
                    input_ids=ids,
                    max_new_tokens=1,
                    do_sample=False,
                    use_cache=True,
                )
            except Exception:
                # Fallback: plain forward is enough to warm up CUDA.
                try:
                    _ = rm(input_ids=ids)
                except Exception:
                    pass
            logger.info(f"[NavRLPolicy] Warmup done for rollout model {idx} on {dev}")

    def reset_pending(self, env_id: int = 0) -> None:
        """Clear pending actions and rollout RGB list for *env_id*. Call on every
        episode reset.

        Also mirrors agent_uninavid.reset():
          - sets run_type = "eval" so model.generate() uses the feat_cache
          - resets the visual feature cache (feat_cache / long_feat_cache)
          - zeroes new_frames counter
        """
        self._pending_chunk[env_id].clear()
        self._rgb_history[env_id].clear()
        self._online_obs_rgb_history[env_id].clear()
        # Reset the feat_cache on the rollout model for this env.
        rollout_idx = min(env_id, len(self._rollout_models) - 1)
        rm = self._rollout_models[rollout_idx]
        rm.config.run_type = "eval"
        rm.get_model().initialize_online_inference_nav_feat_cache()
        rm.get_model().new_frames = 0

    def clear_pending_chunk(self, env_id: int = 0) -> None:
        self._pending_chunk[env_id].clear()

    def get_rollout_state(self) -> Dict[str, Any]:
        return {
            "rgb_history": {
                int(env_id): list(history)
                for env_id, history in self._rgb_history.items()
            },
            "online_obs_rgb_history": {
                int(env_id): list(history)
                for env_id, history in self._online_obs_rgb_history.items()
            },
            "pending_chunk": {
                int(env_id): list(chunk)
                for env_id, chunk in self._pending_chunk.items()
            },
            "current_rollout_logprob_source": str(self._current_rollout_logprob_source),
        }

    def load_rollout_state(self, state: Optional[Dict[str, Any]]) -> None:
        self._rgb_history = defaultdict(
            list,
            {
                int(env_id): list(history)
                for env_id, history in (state or {}).get("rgb_history", {}).items()
            },
        )
        self._online_obs_rgb_history = defaultdict(
            list,
            {
                int(env_id): list(history)
                for env_id, history in (state or {}).get("online_obs_rgb_history", {}).items()
            },
        )
        self._pending_chunk = defaultdict(
            list,
            {
                int(env_id): list(chunk)
                for env_id, chunk in (state or {}).get("pending_chunk", {}).items()
            },
        )
        self._current_rollout_logprob_source = str(
            (state or {}).get("current_rollout_logprob_source", "unknown")
        )

    def _tok_action_word(self, word: str) -> torch.Tensor:
        """Tokenize a single action word."""
        text = word
        return self.tokenizer(
            text, return_tensors="pt", add_special_tokens=False
        ).input_ids[0].to(self.device_str)

    def _get_eos_token_id(self, rollout_model) -> Optional[int]:
        eos_token_id = getattr(getattr(rollout_model, "generation_config", None), "eos_token_id", None)
        if isinstance(eos_token_id, (list, tuple)):
            eos_token_id = eos_token_id[0] if eos_token_id else None
        if eos_token_id is None:
            eos_token_id = self.tokenizer.eos_token_id
        return int(eos_token_id) if eos_token_id is not None else None

    def _raw_token_logprob_entropy(
        self,
        logits_row: torch.Tensor,
        target_token_id: int,
        allowed_token_ids: Optional[Sequence[int]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute token log-prob and entropy.

        If allowed_token_ids is provided, compute the distribution only over
        that constrained support, matching rollout-time LogitsProcessor behavior.
        """
        target_token_id = int(target_token_id)

        if allowed_token_ids is not None:
            allowed_ids = torch.tensor(
                [int(tok_id) for tok_id in allowed_token_ids],
                dtype=torch.long,
                device=logits_row.device,
            )

            match = (allowed_ids == target_token_id).nonzero(as_tuple=False).view(-1)
            if match.numel() == 0:
                raise RuntimeError(
                    "[policy._raw_token_logprob_entropy] target token is not in allowed support: "
                    f"target={target_token_id}, allowed={allowed_ids.tolist()}"
                )

            small_logits = logits_row.index_select(0, allowed_ids)
            log_probs = F.log_softmax(small_logits, dim=-1)
            probs = log_probs.exp()

            chosen_lp = log_probs[int(match[0].item())]
            entropy = -(probs * log_probs).sum()
            return chosen_lp, entropy

        log_probs = F.log_softmax(logits_row, dim=-1)
        chosen_lp = log_probs[target_token_id]
        probs = log_probs.exp()
        entropy = -(probs * log_probs).sum()
        return chosen_lp, entropy

    def _allowed_token_ids_for_chunk_word(
        self,
        word: str,
        *,
        eos_token_id: Optional[int],
    ) -> List[int]:
        if word == EOS_CHUNK_TOKEN:
            if eos_token_id is None:
                raise RuntimeError("[policy] Missing eos_token_id for constrained EOS log-prob.")
            return [int(eos_token_id)]
        return list(self._allowed_action_token_ids)

    def _parse_action_words_from_token_ids(
        self,
        generated_ids: List[int],
    ) -> Tuple[List[str], List[Tuple[int, int]], int]:
        """Parse generated token ids back into action words.

        Trailing EOS is allowed and left unconsumed by the parser.
        """
        words: List[str] = []
        spans: List[Tuple[int, int]] = []
        cursor = 0
        while cursor < len(generated_ids) and len(words) < CHUNK_SIZE:
            tok_id = int(generated_ids[cursor])
            word = self._action_token_id_to_word.get(tok_id)
            if word is None:
                raise RuntimeError(
                    "[policy] Failed to parse generated constrained action tokens "
                    f"at cursor={cursor}, tokens={generated_ids}"
                )
            words.append(word)
            spans.append((cursor, cursor + 1))
            cursor += 1
        if len(words) != CHUNK_SIZE:
            raise RuntimeError(
                "[policy] Generated action sequence does not contain the expected "
                f"{CHUNK_SIZE} actions: tokens={generated_ids}, parsed={words}"
            )
        return words, spans, cursor

    @torch.no_grad()
    def _fill_pending_chunk_from_generate(
        self,
        generated_ids: List[int],
        raw_logits_rows: List[torch.Tensor],
        input_ids: torch.Tensor,
        imgs,
        model=None,
        device: Optional[str] = None,
        env_id: int = 0,
        logprob_source: Optional[str] = None,
    ) -> None:
        """Populate pending chunk metadata from rollout-time raw logits."""
        action_words, word_spans, parsed_upto = self._parse_action_words_from_token_ids(
            generated_ids
        )
        if len(raw_logits_rows) < len(generated_ids):
            raise RuntimeError(
                "[policy] rollout returned fewer raw-logit rows than generated tokens "
                f"(logits={len(raw_logits_rows)}, generated_tokens={len(generated_ids)})"
            )

        token_logprobs: List[torch.Tensor] = []
        rollout_model = model if model is not None else self.model
        eos_token_id = self._get_eos_token_id(rollout_model)
        for tok_pos, tok_id in enumerate(generated_ids[:CHUNK_SIZE]):
            lp_t, _ = self._raw_token_logprob_entropy(
                logits_row=raw_logits_rows[tok_pos].float() / self.sampling_temperature,
                target_token_id=tok_id,
                allowed_token_ids=self._allowed_action_token_ids,
            )
            token_logprobs.append(lp_t)

        trailing_ids = generated_ids[parsed_upto:]
        chunk_words = list(action_words)
        if trailing_ids:
            if eos_token_id is None or trailing_ids != [int(eos_token_id)]:
                raise RuntimeError(
                    "[policy] Expected generated suffix to end with a single EOS token "
                    f"after {CHUNK_SIZE} actions, got trailing_ids={trailing_ids}, "
                    f"generated_ids={generated_ids}"
                )
            chunk_words.append(EOS_CHUNK_TOKEN)

        source = str(logprob_source or getattr(self, "_current_rollout_logprob_source", "unknown"))
        self._pending_chunk[env_id].clear()
        for chunk_idx, (word, (span_start, span_end)) in enumerate(
            zip(action_words, word_spans)
        ):
            self._pending_chunk[env_id].append(
                (
                    ACTION_TOKENS[word],
                    float(torch.stack(token_logprobs[span_start:span_end]).sum().item()),
                    list(chunk_words),
                    chunk_idx,
                    source,
                )
            )

    @torch.no_grad()
    def _raw_logits_rows_for_generated_tokens(
        self,
        input_ids: torch.Tensor,
        imgs,
        generated_ids: List[int],
        model=None,
        device: Optional[str] = None,
    ) -> List[torch.Tensor]:
        """Return raw model logits aligned to each generated token."""
        if model is None:
            model = self.model
        if device is None:
            device = self.device_str
        if not generated_ids:
            return []

        appended_ids = torch.tensor(
            generated_ids, dtype=torch.long, device=device
        )
        full_ids = torch.cat([input_ids[0], appended_ids], dim=0).unsqueeze(0)

        inner = model.get_model()
        _fc_backup = getattr(inner, "feat_cache", None)
        _lfc_backup = getattr(inner, "long_feat_cache", None)
        _weight_backup = getattr(inner, "weight", 1)
        _new_frames_backup = getattr(inner, "new_frames", 0)
        try:
            outputs = model(full_ids, images=imgs)
        finally:
            inner.feat_cache = _fc_backup
            inner.long_feat_cache = _lfc_backup
            inner.weight = _weight_backup
            inner.new_frames = _new_frames_backup

        logits = outputs.logits.float()
        full_len = int(logits.shape[1])
        logit_start = full_len - appended_ids.shape[0] - 1
        print(
            "[policy._raw_logits_rows_for_generated_tokens] "
            f"generated_ids={generated_ids}, logit_start={logit_start}, full_len={full_len}"
        )
        action_logits = logits[
            0,
            logit_start : logit_start + appended_ids.shape[0],
            :,
        ]
        if action_logits.shape[0] != appended_ids.shape[0]:
            raise RuntimeError(
                "[policy._raw_logits_rows_for_generated_tokens] Action-logit alignment mismatch "
                f"(logits_rows={action_logits.shape[0]}, generated_tokens={appended_ids.shape[0]}, "
                f"logit_start={logit_start}, full_len={full_len})"
            )
        return [row for row in action_logits]

    def _build_input_ids(
        self,
        instruction: str,
        rgb_list: List[np.ndarray],
        model=None,
        device: Optional[str] = None,
    ) -> Tuple[torch.Tensor, int, List]:
        """Build input_ids exactly as ``predict_inference`` in agent_uninavid.py.

        Parameters
        ----------
        model : optional
            Rollout model whose config is queried.  Defaults to self.model.
        device : optional
            CUDA device string for tensor placement.  Defaults to self.device_str.

        Returns
        -------
        input_ids : Tensor (1, L)
        input_token_len : int
            Length of the raw ``input_ids`` prefix before ``generate()`` appends
            new tokens. This matches ``agent_uninavid.predict_inference()`` and
            is only used for slicing ``generate().sequences``.
        imgs : list       – processed image tensor list for model
        """
        if model is None:
            model = self.model
        if device is None:
            device = self.device_str

        input_ids, input_token_len, question_for_prompt = self._build_prompt_input_ids(
            instruction,
            model=model,
            device=device,
        )
        imgs = self._process_images(rgb_list if rgb_list else [], device=device)
        model.get_model().new_frames = len(rgb_list)
        model.update_prompt([[question_for_prompt]])

        return input_ids, input_token_len, imgs

    def _build_prompt_input_ids(
        self,
        instruction: str,
        *,
        model=None,
        device: Optional[str] = None,
    ) -> Tuple[torch.Tensor, int, str]:
        if model is None:
            model = self.model
        if device is None:
            device = self.device_str

        qs = PROMPT_TEMPLATE.format(instruction)
        question = qs

        if model.config.mm_use_im_start_end:
            qs = (DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN
                  + DEFAULT_IM_END_TOKEN + "\n" + qs.replace("<image>", ""))
        else:
            qs = DEFAULT_IMAGE_TOKEN + "\n" + qs.replace("<image>", "")

        conv = conv_templates[self.conv_mode].copy()
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()

        token_prompt = tokenizer_image_token(
            prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
        ).to(device)

        tok_vs = self._tok_video_start.to(device)
        tok_ve = self._tok_video_end.to(device)
        tok_is = self._tok_image_start.to(device)
        tok_ie = self._tok_image_end.to(device)
        tok_ns = self._tok_nav_special.to(device)
        tok_sep = self._tok_image_sep.to(device)

        indices = torch.where(token_prompt == IMAGE_TOKEN_INDEX)[0]
        new_list: List[torch.Tensor] = []
        while indices.numel() > 0:
            idx = int(indices[0].item())
            new_list.append(token_prompt[:idx])
            new_list.append(tok_vs)
            new_list.append(tok_sep)
            new_list.append(token_prompt[idx: idx + 1])
            new_list.append(tok_ve)
            new_list.append(tok_is)
            new_list.append(tok_ie)
            new_list.append(tok_ns)
            token_prompt = token_prompt[idx + 1:]
            indices = torch.where(token_prompt == IMAGE_TOKEN_INDEX)[0]
        if token_prompt.numel() > 0:
            new_list.append(token_prompt)

        input_ids = torch.cat(new_list, dim=0).unsqueeze(0)
        input_token_len = input_ids.shape[1]
        question_for_prompt = question.replace(DEFAULT_IMAGE_TOKEN, "").replace("\n", "")
        return input_ids, input_token_len, question_for_prompt

    def _prepare_observation_inputs(
        self,
        obs: Dict[str, Any],
        *,
        model=None,
        device: Optional[str] = None,
    ) -> Tuple[torch.Tensor, int, List]:
        if model is None:
            model = self.model
        if device is None:
            device = self.device_str

        instruction = obs.get("instruction", "Navigate to the target object.")
        images = obs.get("images")
        if images is not None:
            input_ids, input_token_len, question_for_prompt = self._build_prompt_input_ids(
                instruction,
                model=model,
                device=device,
            )
            if isinstance(images, list):
                imgs = [img.to(device=device, dtype=self.dtype) for img in images]
                num_frames = int(imgs[0].shape[0]) if imgs else 0
            else:
                imgs = [images.to(device=device, dtype=self.dtype)]
                num_frames = int(images.shape[0])
            model.get_model().new_frames = num_frames
            model.update_prompt([[question_for_prompt]])
            return input_ids, int(input_token_len), imgs

        rgb_for_forward = obs.get("video_frames")
        if rgb_for_forward is None:
            rgb_for_forward = obs.get("_rgb_history")
        if rgb_for_forward is None:
            raise RuntimeError(
                "[policy._prepare_observation_inputs] Missing images/video_frames/_rgb_history in obs."
            )

        input_ids, input_token_len, imgs = self._build_input_ids(
            instruction,
            rgb_for_forward,
            model=model,
            device=device,
        )
        return input_ids, int(input_token_len), imgs

    def _rebuild_behavior_rgb_histories(
        self,
        *,
        transitions: Optional[List[Any]] = None,
        obs_batch: Optional[List[Dict[str, Any]]] = None,
        env_ids: Optional[List[int]] = None,
    ) -> None:
        """Attach behavior RGB histories, skipping observations that already have them."""
        if transitions is not None:
            episode_rgb_by_env: Dict[int, List[Any]] = defaultdict(list)
            chunk_snapshot_by_env: Dict[int, List[Any]] = defaultdict(list)

            for transition in transitions:
                env_id = int(getattr(transition, "rollout_env_id", 0))
                obs = transition.obs if isinstance(transition.obs, dict) else {}
                if obs.get("_rgb_history") is not None:
                    if bool(getattr(transition, "done", False)):
                        episode_rgb_by_env[env_id].clear()
                        chunk_snapshot_by_env[env_id].clear()
                    continue

                rgb = obs.get("rgb")
                if rgb is None:
                    raise RuntimeError(
                        f"[policy._rebuild_behavior_rgb_histories] Transition for env {env_id} "
                        "is missing rgb."
                    )

                episode_rgb_by_env[env_id].append(rgb)

                if int(getattr(transition, "chunk_idx", 0)) <= 0 or not chunk_snapshot_by_env[env_id]:
                    behavior_rgb_history = list(episode_rgb_by_env[env_id])
                    chunk_snapshot_by_env[env_id] = list(behavior_rgb_history)
                else:
                    behavior_rgb_history = list(chunk_snapshot_by_env[env_id])

                obs["_rgb_history"] = behavior_rgb_history

                if bool(getattr(transition, "done", False)):
                    episode_rgb_by_env[env_id].clear()
                    chunk_snapshot_by_env[env_id].clear()

            return

        if obs_batch is None:
            return

        if env_ids is None:
            env_ids = list(range(len(obs_batch)))

        for obs, env_id in zip(obs_batch, env_ids):
            if not isinstance(obs, dict):
                continue
            if obs.get("_rgb_history") is not None:
                continue

            rgb = obs.get("rgb")
            if rgb is None:
                raise RuntimeError(
                    f"[policy._rebuild_behavior_rgb_histories] Current obs for env {env_id} "
                    "is missing rgb."
                )

            self._online_obs_rgb_history[int(env_id)].append(rgb)
            obs["_rgb_history"] = list(self._online_obs_rgb_history[int(env_id)])


    # ------------------------------------------------------------------
    # Fine-tuning setup
    # ------------------------------------------------------------------

    def _apply_lora(
        self,
        rank: int,
        alpha: float,
        dropout: float,
        target_modules: Optional[List[str]],
    ) -> None:
        try:
            from peft import get_peft_model, LoraConfig, TaskType  # type: ignore
        except ImportError as exc:
            raise ImportError("Install peft: `pip install peft`") from exc

        if target_modules is None:
            target_modules = ["q_proj", "v_proj", "k_proj", "o_proj",
                              "gate_proj", "up_proj", "down_proj"]

        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=rank,
            lora_alpha=alpha,
            lora_dropout=dropout,
            target_modules=target_modules,
            bias="none",
        )
        self.model = get_peft_model(self.model, lora_cfg)
        print("[NavRLPolicy] LoRA applied.")
        self.model.print_trainable_parameters()

    def _unfreeze_last_n(self, n: int) -> None:
        """Unfreeze the last *n* transformer layers and the LM head."""
        # Locate LLM transformer layers (handles both LLaVA-style and raw LLaMA)
        llm = getattr(self.model, "model", self.model)
        layers = getattr(llm, "layers", None)
        if layers is None:
            raise RuntimeError("Cannot locate transformer layers in model.model.layers")

        num_layers = len(layers)
        n = min(n, num_layers)
        print(f"[NavRLPolicy] Unfreezing last {n}/{num_layers} transformer layers + lm_head")

        for layer in layers[-n:]:
            for p in layer.parameters():
                p.requires_grad_(True)

        # Always unfreeze LM head
        lm_head = getattr(self.model, "lm_head", None)
        if lm_head is not None:
            for p in lm_head.parameters():
                p.requires_grad_(True)

    def _count_trainable(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def _words_to_context_tokens(
        self,
        words: List[str],
        *,
        device: torch.device,
        eos_token_id: Optional[int],
    ) -> List[torch.Tensor]:
        tokens: List[torch.Tensor] = []
        for word in words:
            if word == EOS_CHUNK_TOKEN:
                if eos_token_id is None:
                    raise RuntimeError(
                        "[policy] Missing eos_token_id while building chunk tokens."
                    )
                tok = torch.tensor([eos_token_id], dtype=torch.long, device=device)
            else:
                tok = self._tok_action_word(word).to(device)
            tokens.append(tok)
        return tokens

    # ------------------------------------------------------------------
    # Forward (policy + value)
    # ------------------------------------------------------------------

    def encode_observations_with_grad(
        self,
        obs_batch: List[Dict],
        verbose: bool = False,
    ) -> torch.Tensor:
        """Encode observations into state embeddings before any action tokens.

        This is the shared state representation used by Offline RL heads
        (V/Q) and by constrained PPO value heads.
        """
        _prev_run_type = getattr(self.model.config, "run_type", "train")
        self.model.config.run_type = "train"
        try:
            embeddings: List[torch.Tensor] = []
            for obs in obs_batch:
                embeddings.append(self._encode_single_observation(obs, verbose=verbose))
            return torch.stack(embeddings, dim=0)
        finally:
            self.model.config.run_type = _prev_run_type

    def _encode_single_observation(
        self,
        obs: Dict,
        verbose: bool = False,
    ) -> torch.Tensor:
        input_ids, _, imgs = self._prepare_observation_inputs(obs)
        outputs = self.model(
            input_ids,
            images=imgs,
            output_hidden_states=True,
        )
        last_hidden = outputs.hidden_states[-1]
        prefix_hidden = last_hidden[0, input_ids.shape[1] - 1, :]
        if verbose:
            print(
                "[policy._encode_single_observation] "
                f"input_len={input_ids.shape[1]} hidden_shape={tuple(prefix_hidden.shape)}"
            )
        return prefix_hidden

    def forward_with_grad(
        self,
        obs_batch: List[Dict],
        action_ids: torch.Tensor,               # (B,) int64
        chunk_seq_words_batch: Optional[List[Optional[List[str]]]] = None,
        chunk_idx_batch: Optional[List[int]] = None,
        return_value: bool = True,
        verbose: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Run a batch through the model; compute log-probs and values.

        Parameters
        ----------
        obs_batch : list of observation dicts
        action_ids : Tensor (B,)
        chunk_seq_words_batch : list of chunk_seq_words (one per sample), optional
        chunk_idx_batch : list of chunk_idx (one per sample), optional
        return_value : bool

        Returns
        -------
        dict with "logprobs" (B,), "entropy" (B,), optionally "values" (B,)
        """
        # Switch to train mode so feat_cache is bypassed; gradients flow correctly.
        # Restore original run_type after the batch (it will be "eval" during rollout).
        _prev_run_type = getattr(self.model.config, "run_type", "train")
        self.model.config.run_type = "train"
        try:
            return self._forward_with_grad_inner(
                obs_batch, action_ids,
                chunk_seq_words_batch, chunk_idx_batch,
                return_value,
                verbose=verbose,
            )
        finally:
            self.model.config.run_type = _prev_run_type

    def _forward_with_grad_inner(
        self,
        obs_batch: List[Dict],
        action_ids: torch.Tensor,
        chunk_seq_words_batch,
        chunk_idx_batch,
        return_value: bool,
        verbose: bool = False,
    ) -> Dict[str, torch.Tensor]:
        self._rebuild_behavior_rgb_histories(obs_batch=obs_batch)

        B = len(obs_batch)
        logprobs_list: List[torch.Tensor] = []
        entropy_list: List[torch.Tensor] = []
        values_list: List[torch.Tensor] = []

        for i, obs in enumerate(obs_batch):
            csw = chunk_seq_words_batch[i] if chunk_seq_words_batch else None
            cidx = chunk_idx_batch[i] if chunk_idx_batch else 0
            lp, ent, val = self._forward_single(
                obs, int(action_ids[i].item()),
                return_value=return_value,
                chunk_seq_words=csw,
                chunk_idx=cidx,
                verbose=verbose,
            )
            logprobs_list.append(lp)
            entropy_list.append(ent)
            if val is not None:
                values_list.append(val)

        out: Dict[str, torch.Tensor] = {
            "logprobs": torch.stack(logprobs_list),   # (B,)
            "entropy": torch.stack(entropy_list),     # (B,)
        }
        if values_list:
            out["values"] = torch.stack(values_list)  # (B,)
        return out

    def forward_chunks_with_grad(
        self,
        obs_batch: List[Dict],
        chunk_seq_words_batch: List[List[str]],
        executed_action_counts: List[int],
        return_value: bool = True,
        verbose: bool = False,
    ) -> Dict[str, torch.Tensor]:
        _prev_run_type = getattr(self.model.config, "run_type", "train")
        self.model.config.run_type = "train"
        try:
            logprobs_list: List[torch.Tensor] = []
            entropy_list: List[torch.Tensor] = []
            values_list: List[torch.Tensor] = []

            for obs, chunk_seq_words, executed_action_count in zip(
                obs_batch,
                chunk_seq_words_batch,
                executed_action_counts,
            ):
                lp, ent, val = self._forward_chunk_single(
                    obs=obs,
                    chunk_seq_words=chunk_seq_words,
                    executed_action_count=executed_action_count,
                    return_value=return_value,
                    verbose=verbose,
                )
                logprobs_list.append(lp)
                entropy_list.append(ent)
                if val is not None:
                    values_list.append(val)

            out: Dict[str, torch.Tensor] = {
                "logprobs": torch.stack(logprobs_list),
                "entropy": torch.stack(entropy_list),
            }
            if values_list:
                out["values"] = torch.stack(values_list)
            return out
        finally:
            self.model.config.run_type = _prev_run_type

    def _forward_chunk_single(
        self,
        obs: Dict,
        chunk_seq_words: List[str],
        executed_action_count: int,
        return_value: bool = True,
        verbose: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        action_words = [word for word in chunk_seq_words if word != EOS_CHUNK_TOKEN]
        if executed_action_count <= 0 or executed_action_count > len(action_words):
            raise RuntimeError(
                "[policy._forward_chunk_single] Invalid executed_action_count "
                f"{executed_action_count} for chunk_seq_words={chunk_seq_words}"
            )

        target_words = list(action_words[:executed_action_count])

        input_ids, _, imgs = self._prepare_observation_inputs(obs)
        eos_token_id = self._get_eos_token_id(self.model)
        context_tok_list = self._words_to_context_tokens(
            target_words,
            device=input_ids.device,
            eos_token_id=eos_token_id,
        )
        all_context = torch.cat(context_tok_list, dim=0)
        target_ids: List[int] = [int(tok_id) for tok in context_tok_list for tok_id in tok.tolist()]
        allowed_token_ids_by_token: List[List[int]] = []
        for word, tok in zip(target_words, context_tok_list):
            allowed_ids = self._allowed_token_ids_for_chunk_word(word, eos_token_id=eos_token_id)
            allowed_token_ids_by_token.extend([allowed_ids] * int(tok.shape[0]))

        chosen_lp_terms: List[torch.Tensor] = []
        entropy_terms: List[torch.Tensor] = []
        value = None
        T_ctx = all_context.shape[0]
        T_target = len(target_ids)
        full_ids = torch.cat([input_ids[0], all_context], dim=0).unsqueeze(0)
        if verbose:
            print(
                f"[policy._forward_chunk_single] full_ids_len={full_ids.shape[1]}, "
                f"T_ctx={T_ctx}, T_target={T_target}, executed_action_count={executed_action_count}"
            )

        outputs = self.model(
            full_ids,
            images=imgs,
            output_hidden_states=return_value,
        )
        logits = outputs.logits / self.sampling_temperature
        if not torch.isfinite(logits).all():
            nan_cnt = int(torch.isnan(logits).sum().item())
            inf_cnt = int(torch.isinf(logits).sum().item())
            hist_len = int(imgs[0].shape[0]) if imgs else 0
            raise RuntimeError(
                "[policy._forward_chunk_single] Non-finite logits detected "
                f"(executed_action_count={executed_action_count}, "
                f"rgb_hist_len={hist_len}, nan={nan_cnt}, inf={inf_cnt}, "
                f"shape={tuple(logits.shape)})"
            )

        full_len = int(logits.shape[1])
        context_token_start = full_len - T_ctx
        logit_start = context_token_start - 1
        action_logits = logits[
            0,
            logit_start: logit_start + T_target,
            :,
        ]
        if action_logits.shape[0] != T_target:
            raise RuntimeError(
                "[policy._forward_chunk_single] Action-logit alignment mismatch "
                f"(logits_rows={action_logits.shape[0]}, target_tokens={T_target}, "
                f"logit_start={logit_start}, full_len={full_len})"
            )

        for local_pos, tok_id in enumerate(target_ids):
            lp_t, ent_t = self._raw_token_logprob_entropy(
                logits_row=action_logits[local_pos],
                target_token_id=tok_id,
                allowed_token_ids=allowed_token_ids_by_token[local_pos],
            )
            chosen_lp_terms.append(lp_t)
            entropy_terms.append(ent_t)

        if return_value and outputs.hidden_states is not None:
            last_hidden = outputs.hidden_states[-1]
            prefix_hidden = last_hidden[0, context_token_start - 1, :].float()
            value = self.value_head(prefix_hidden.unsqueeze(0)).squeeze(0)
            if not torch.isfinite(value):
                raise RuntimeError(
                    "[policy._forward_chunk_single] Non-finite value head output detected "
                    f"(executed_action_count={executed_action_count})"
                )

        chosen_lp = torch.stack(chosen_lp_terms).sum() / float(executed_action_count)
        entropy = torch.stack(entropy_terms).mean()
        if not torch.isfinite(chosen_lp):
            raise RuntimeError(
                "[policy._forward_chunk_single] Non-finite chosen log-prob detected "
                f"(executed_action_count={executed_action_count})"
            )
        if not torch.isfinite(entropy):
            raise RuntimeError(
                "[policy._forward_chunk_single] Non-finite entropy detected "
                f"(executed_action_count={executed_action_count})"
            )

        return chosen_lp, entropy, value

    def _forward_single(
        self,
        obs: Dict,
        action_id: int,
        return_value: bool = True,
        chunk_seq_words: Optional[List[str]] = None,
        chunk_idx: int = 0,
        verbose: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Forward pass for a single transition.

        Parameters
        ----------
        obs : dict
            Must contain "instruction" and "rgb" (and optionally
            "_rgb_history" for the full video history used at generate time).
        action_id : int
        return_value : bool
        chunk_seq_words : list of str, optional
            Full generated chunk for this step. The final element may be
            EOS_CHUNK_TOKEN, e.g. ["forward", "left", "right", "stop", "<eos>"].
            When provided, log-prob = p(a_{chunk_idx} | obs, a_0..a_{chunk_idx-1}).
        chunk_idx : int
        verbose : bool
            If True, print detailed information about the forward pass.

        Returns (logprob, entropy, value).
        """
        instruction = obs.get("instruction", "Navigate to the target object.")
        # Use the behavior RGB history attached by the trainer / rollout pipeline.
        rgb_for_forward = obs.get("_rgb_history")
        if rgb_for_forward is None:
            raise RuntimeError(
                "[policy._forward_single] Missing _rgb_history in obs; "
                f"action_id={action_id}, chunk_idx={chunk_idx}"
            )
        

        input_ids, _, imgs = self._build_input_ids(instruction, rgb_for_forward)

        # ---- Build causal context tokens --------------------------------
        eos_token_id = self._get_eos_token_id(self.model)
        if chunk_seq_words and len(chunk_seq_words) > 0:
            if chunk_idx >= len(chunk_seq_words):
                raise RuntimeError(
                    "[policy._forward_single] chunk_idx exceeds chunk_seq_words "
                    f"(chunk_idx={chunk_idx}, chunk_seq_words={chunk_seq_words})"
                )
            context_tok_list: List[torch.Tensor] = []
            for word in chunk_seq_words[: chunk_idx + 1]:
                if word == EOS_CHUNK_TOKEN:
                    if eos_token_id is None:
                        raise RuntimeError(
                            "[policy._forward_single] Missing eos_token_id for EOS target."
                        )
                    tok = torch.tensor([eos_token_id], dtype=torch.long, device=input_ids.device)
                else:
                    tok = self._tok_action_word(word)
                context_tok_list.append(tok)
            target_pos = chunk_idx
        else:
            word = ACTION_TEXT[action_id] if action_id in ACTION_TEXT else EOS_CHUNK_TOKEN
            if word == EOS_CHUNK_TOKEN:
                if eos_token_id is None:
                    raise RuntimeError(
                        "[policy._forward_single] Missing eos_token_id for EOS target."
                    )
                tok = torch.tensor([eos_token_id], dtype=torch.long, device=input_ids.device)
            else:
                tok = self._tok_action_word(word)
            context_tok_list = [tok]
            target_pos = 0

        all_context = torch.cat(context_tok_list, dim=0)
        target_tok = context_tok_list[target_pos]
        target_ids: List[int] = [int(t) for t in target_tok.tolist()]
        target_word = chunk_seq_words[target_pos] if chunk_seq_words and len(chunk_seq_words) > 0 else word
        target_allowed_ids = self._allowed_token_ids_for_chunk_word(
            target_word,
            eos_token_id=eos_token_id,
        )
        target_offset = sum(tok.shape[0] for tok in context_tok_list[:target_pos])

        chosen_lp_terms: List[torch.Tensor] = []
        entropy_terms: List[torch.Tensor] = []
        value = None
        T_ctx = all_context.shape[0]
        T_target = len(target_ids)
        full_ids = torch.cat([input_ids[0], all_context], dim=0).unsqueeze(0)
        if verbose:
            print(
                f"[policy._forward_single] full_ids_len={full_ids.shape[1]}, "
                f"target_pos={target_pos}, target_offset={target_offset}, T_target={T_target}"
            )

        outputs = self.model(
            full_ids,
            images=imgs,
            output_hidden_states=return_value,
        )
        logits = outputs.logits / self.sampling_temperature
        if not torch.isfinite(logits).all():
            nan_cnt = int(torch.isnan(logits).sum().item())
            inf_cnt = int(torch.isinf(logits).sum().item())
            hist_len = len(rgb_for_forward)
            raise RuntimeError(
                "[policy._forward_single] Non-finite logits detected "
                f"(action_id={action_id}, chunk_idx={chunk_idx}, "
                f"rgb_hist_len={hist_len}, nan={nan_cnt}, inf={inf_cnt}, "
                f"shape={tuple(logits.shape)})"
            )

        full_len = int(logits.shape[1])
        context_token_start = full_len - T_ctx
        logit_start = context_token_start - 1 + target_offset
        if verbose:
            print(
                f"[policy._forward_single] "
                f"target_ids={target_ids}, logit_start={logit_start}, full_len={full_len}"
            )

        action_logits = logits[
            0,
            logit_start : logit_start + T_target,
            :,
        ]
        greedy_ids = torch.argmax(action_logits, dim=-1).tolist()
        greedy_text = self.tokenizer.decode(
            greedy_ids,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )

        if action_logits.shape[0] != T_target:
            raise RuntimeError(
                "[policy._forward_single] Action-logit alignment mismatch "
                f"(action_id={action_id}, chunk_idx={chunk_idx}, "
                f"logits_rows={action_logits.shape[0]}, target_tokens={T_target}, "
                f"logit_start={logit_start}, target_offset={target_offset}, full_len={full_len})"
            )

        for local_pos, tok_id in enumerate(target_ids):
            lp_t, ent_t = self._raw_token_logprob_entropy(
                logits_row=action_logits[local_pos],
                target_token_id=tok_id,
                allowed_token_ids=target_allowed_ids,
            )
            chosen_lp_terms.append(lp_t)
            entropy_terms.append(ent_t)

        if return_value and outputs.hidden_states is not None:
            last_hidden = outputs.hidden_states[-1]
            prefix_hidden = last_hidden[0, context_token_start - 1, :].float()
            value = self.value_head(prefix_hidden.unsqueeze(0)).squeeze(0)
            if not torch.isfinite(value):
                raise RuntimeError(
                    "[policy._forward_single] Non-finite value head output detected "
                    f"(action_id={action_id}, chunk_idx={chunk_idx})"
                )

        chosen_lp = torch.stack(chosen_lp_terms).sum()
        if verbose:
            print(
                f"[policy._forward_single] "
                f"greedy_action_ids={greedy_ids}, "
                f"greedy_action_text={greedy_text!r}, "
                f"greedy_matches_target={greedy_ids == target_ids} "
                f"chosen_lp={chosen_lp.item():.4f} for action_id={action_id}, chunk_idx={chunk_idx}"
            )
        entropy = torch.stack(entropy_terms).mean()
        if not torch.isfinite(chosen_lp):
            raise RuntimeError(
                "[policy._forward_single] Non-finite chosen log-prob detected "
                f"(action_id={action_id}, chunk_idx={chunk_idx})"
            )
        if not torch.isfinite(entropy):
            raise RuntimeError(
                "[policy._forward_single] Non-finite entropy detected "
                f"(action_id={action_id}, chunk_idx={chunk_idx})"
            )

        # ---- Value head -------------------------------------------------
        return chosen_lp, entropy, value

    # ------------------------------------------------------------------
    # Multi-GPU rollout helpers
    # ------------------------------------------------------------------

    def _load_rollout_model(self, dev: str, dtype: torch.dtype):
        """Load a frozen inference-only copy of the base model onto *dev*.

        The copy gets the same LoRA adapters as the training model and has all
        parameters frozen.  Call sync_inference_models() after each PPO update
        to keep the LoRA weights in sync.
        """
        model_name = get_model_name_from_path(self._model_path)
        _, inf_model, _, _ = load_pretrained_model(
            self._model_path,
            self._model_base,
            model_name,
            device_map={"":  dev},      # pin entirely to dev, no auto-shard
        )
        inf_model.to(device=dev, dtype=dtype)

        # Apply the same LoRA structure so we can copy weights later.
        try:
            from peft import get_peft_model, LoraConfig, TaskType  # type: ignore
        except ImportError as exc:
            raise ImportError("Install peft: `pip install peft`") from exc

        tgt = self._lora_target_modules or [
            "q_proj", "v_proj", "k_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ]
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=self._lora_rank,
            lora_alpha=self._lora_alpha,
            lora_dropout=self._lora_dropout,
            target_modules=tgt,
            bias="none",
        )
        inf_model = get_peft_model(inf_model, lora_cfg)

        # Copy current LoRA weights from the training model.
        src_sd = self.model.state_dict()
        dst_sd = inf_model.state_dict()
        for k in dst_sd:
            if "lora_" in k and k in src_sd:
                dst_sd[k].copy_(src_sd[k].to(dev))
        inf_model.load_state_dict(dst_sd, strict=False)

        # Freeze everything – inference only.
        for p in inf_model.parameters():
            p.requires_grad_(False)
        inf_model.eval()
        inf_model.config.run_type = "eval"
        inf_model.get_model().initialize_online_inference_nav_feat_cache()
        inf_model.get_model().new_frames = 0
        return inf_model

    def sync_inference_models(self) -> None:
        """Copy LoRA weights from the training model (GPU 0) to all inference
        copies (GPU 1, GPU 2, …).  Call after every PPO update."""
        if len(self._rollout_models) <= 1:
            return
        src_sd = self.model.state_dict()
        for inf_model, dev in zip(self._rollout_models[1:], self._rollout_devices[1:]):
            dst_sd = inf_model.state_dict()
            for k in dst_sd:
                if "lora_" in k and k in src_sd:
                    dst_sd[k].copy_(src_sd[k].to(dev))
            inf_model.load_state_dict(dst_sd, strict=False)

    # ------------------------------------------------------------------
    # Inference (no grad) – used during rollout collection
    # ------------------------------------------------------------------

    @torch.no_grad()
    def act(
        self,
        obs: Dict,
        env_id: int = 0,
    ) -> Tuple[int, float, List[str], int]:
        """Sample one action from the policy using a 4-action chunk."""
        rollout_idx = min(env_id, len(self._rollout_models) - 1)
        rollout_model = self._rollout_models[rollout_idx]
        rollout_dev = self._rollout_devices[rollout_idx]

        if obs.get("rgb") is not None:
            self._rgb_history[env_id].append(obs["rgb"])

        if self._pending_chunk[env_id]:
            action_id, lp, cw, ci, logprob_source = self._pending_chunk[env_id].pop(0)
            obs["_logprob_source"] = str(logprob_source)
            return action_id, lp, cw, ci

        rgb_input = list(self._rgb_history[env_id])
        if not rgb_input and obs.get("rgb") is not None:
            rgb_input = [obs["rgb"]]
        self._rgb_history[env_id].clear()

        instruction = obs.get("instruction", "Navigate to the target object.")
        input_ids, input_token_len, imgs = self._build_input_ids(
            instruction, rgb_input, model=rollout_model, device=rollout_dev
        )
        eos_token_id = self._get_eos_token_id(rollout_model)
        logits_processor = [
            ActionWordLogitsProcessor(
                action_token_ids=self._action_token_ids,
                chunk_size=CHUNK_SIZE,
                input_token_len=input_token_len,
                eos_token_id=eos_token_id,
            )
        ]
        gen_out = rollout_model.generate(
            input_ids=input_ids,
            images=imgs,
            do_sample=True,
            temperature=self.sampling_temperature,
            max_new_tokens=CHUNK_SIZE + 1,
            logits_processor=logits_processor,
            output_scores=True,
            output_logits=True,
            return_dict_in_generate=True,
            pad_token_id=eos_token_id,
            eos_token_id=eos_token_id,
            use_cache=True,
        )
        gen_cfg = getattr(rollout_model, "generation_config", None)
        obs["_sampling_config"] = {
            "do_sample": True,
            "temperature": float(self.sampling_temperature),
            "top_k": None if gen_cfg is None else getattr(gen_cfg, "top_k", None),
            "top_p": None if gen_cfg is None else getattr(gen_cfg, "top_p", None),
            "repetition_penalty": None if gen_cfg is None else getattr(gen_cfg, "repetition_penalty", None),
        }
        n_diff_input_output = (
            input_ids != gen_out.sequences[:, :input_token_len]
        ).sum().item()
        if n_diff_input_output > 0:
            print(
                f"[policy.act] Warning: {n_diff_input_output} output_ids differ "
                "from the input_ids prefix"
            )

        generated_ids = gen_out.sequences[0, input_token_len:].tolist()
        raw_logits = getattr(gen_out, "logits", None)
        if raw_logits is not None:
            logprob_source = "gen_out.logits"
            self._current_rollout_logprob_source = logprob_source
            raw_logits_rows = [
                row[0].float() for row in raw_logits[: len(generated_ids)]
            ]
        else:
            logprob_source = "fallback_raw_logits_rows"
            self._current_rollout_logprob_source = logprob_source
            raw_logits_rows = self._raw_logits_rows_for_generated_tokens(
                input_ids=input_ids,
                imgs=imgs,
                generated_ids=generated_ids,
                model=rollout_model,
                device=rollout_dev,
            )
        self._fill_pending_chunk_from_generate(
            generated_ids=generated_ids,
            raw_logits_rows=raw_logits_rows,
            input_ids=input_ids,
            imgs=imgs,
            model=rollout_model,
            device=rollout_dev,
            env_id=env_id,
            logprob_source=logprob_source,
        )

        action_id, lp, cw, ci, logprob_source = self._pending_chunk[env_id].pop(0)
        obs["_logprob_source"] = str(logprob_source)
        return action_id, lp, cw, ci

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _process_images(
        self,
        rgb_list: List[np.ndarray],
        device: Optional[str] = None,
    ) -> List[torch.Tensor]:
        """Process RGB frames exactly as agent_uninavid.process_images:
        pass the raw numpy batch directly to image_processor.preprocess.
        No manual aspect-ratio padding — the processor handles resizing.
        """
        if not rgb_list:
            return []
        if device is None:
            device = self.device_str
        batch_image = np.asarray([np.asarray(f) for f in rgb_list])  # (N, H, W, 3)
        video = self.image_processor.preprocess(
            batch_image, return_tensors="pt"
        )["pixel_values"].to(device=device, dtype=self.dtype)
        return [video]

    def _prepare_map_tensor(self, *args, **kwargs):  # kept for API compat, unused
        return None

    def save_policy(self, path: str) -> None:
        """Save trainable weights (LoRA adapters / unfrozen layers + value head)."""
        os.makedirs(path, exist_ok=True)
        if self.finetune_mode == "lora":
            self.model.save_pretrained(path)
        else:
            trainable_sd = {
                k: v for k, v in self.model.state_dict().items()
                if any(k == n for n, p in self.model.named_parameters() if p.requires_grad)
            }
            torch.save(trainable_sd, f"{path}/policy_weights.pt")
        torch.save(self.value_head.state_dict(), f"{path}/value_head.pt")
        print(f"[NavRLPolicy] Saved to {path}")

    def load_policy(self, path: str) -> None:
        """Load trainable weights saved by save_policy().

        Works for both finetune_mode='lora' and 'last_n_layers'.
        Call AFTER the policy is fully initialised (LoRA applied, etc.).
        """
        if self.finetune_mode == "lora":
            # Load LoRA adapter weights into the already-initialised PeftModel.
            # load_adapter() expects the directory written by save_pretrained().
            self.model.load_adapter(path, adapter_name="default")
            self.model.set_adapter("default")
        else:
            saved_sd = torch.load(f"{path}/policy_weights.pt",
                                  map_location=self.device_str)
            self.model.load_state_dict(saved_sd, strict=False)

        vh_path = os.path.join(path, "value_head.pt")
        if os.path.exists(vh_path):
            self.value_head.load_state_dict(
                torch.load(vh_path, map_location=self.device_str)
            )
        print(f"[NavRLPolicy] Loaded from {path}")

    def export_hf_pretrained(self, path: str) -> None:
        """Export a HuggingFace-style full model directory for eval scripts.

        Output includes files such as:
        - config.json
        - pytorch_model-*.bin / pytorch_model.bin.index.json
        - tokenizer files
        """
        os.makedirs(path, exist_ok=True)

        def _normalize_generation_config_for_export(model_obj: nn.Module) -> None:
            gen_cfg = getattr(model_obj, "generation_config", None)
            if gen_cfg is None:
                return

            do_sample = bool(getattr(gen_cfg, "do_sample", False))
            temperature = getattr(gen_cfg, "temperature", 1.0)
            top_p = getattr(gen_cfg, "top_p", 1.0)

            uses_sampling_args = (
                (temperature is not None and float(temperature) != 1.0)
                or (top_p is not None and float(top_p) < 1.0)
            )
            if (not do_sample) and uses_sampling_args:
                logger.warning(
                    "[NavRLPolicy] generation_config has do_sample=False with sampling args "
                    "(temperature=%s, top_p=%s). For export compatibility, setting do_sample=True.",
                    temperature,
                    top_p,
                )
                gen_cfg.do_sample = True

        def _save_model_pretrained(model_obj: nn.Module, out_dir: str) -> None:
            _normalize_generation_config_for_export(model_obj)
            try:
                model_obj.save_pretrained(out_dir, safe_serialization=False)
            except ValueError as exc:
                if "generation config instance is invalid" not in str(exc):
                    raise
                logger.warning(
                    "[NavRLPolicy] save_pretrained failed due to generation_config validation; "
                    "retrying once after normalization: %s",
                    exc,
                )
                _normalize_generation_config_for_export(model_obj)
                model_obj.save_pretrained(out_dir, safe_serialization=False)

        if self.finetune_mode == "lora":
            if hasattr(self.model, "merge_and_unload"):
                logger.info("[NavRLPolicy] Exporting merged LoRA model to %s", path)
                merged_model = self.model.merge_and_unload()
                _save_model_pretrained(merged_model, path)
            else:
                logger.warning(
                    "[NavRLPolicy] LoRA mode but merge_and_unload() is unavailable; "
                    "exporting current model as-is to %s",
                    path,
                )
                _save_model_pretrained(self.model, path)
        else:
            logger.info("[NavRLPolicy] Exporting full model to %s", path)
            _save_model_pretrained(self.model, path)

        self.tokenizer.save_pretrained(path)
        print(f"[NavRLPolicy] Exported HF pretrained model to {path}")
