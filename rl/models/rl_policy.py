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
from typing import Dict, List, Optional, Tuple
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
# Chunk size matches agent_uninavid.py: `if len(self.pending_action_list) == 2: break`
CHUNK_SIZE = 2


class ActionWordLogitsProcessor(LogitsProcessor):
    """Constrain generation to action-word token sequences only.

    The model must emit exactly CHUNK_SIZE actions (token-level), then EOS.
    """

    def __init__(
        self,
        valid_sequences: List[List[int]],
        prefix_len: int,
        eos_token_id: Optional[int],
    ) -> None:
        super().__init__()
        self.valid_sequences = valid_sequences
        self.prefix_len = int(prefix_len)
        self.eos_token_id = int(eos_token_id) if eos_token_id is not None else None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        for b in range(input_ids.shape[0]):
            generated = input_ids[b, self.prefix_len:].tolist()
            allowed: set = set()
            matched_complete = False

            for seq in self.valid_sequences:
                if len(generated) > len(seq):
                    continue
                if seq[:len(generated)] != generated:
                    continue
                if len(generated) == len(seq):
                    matched_complete = True
                else:
                    allowed.add(seq[len(generated)])

            if matched_complete and self.eos_token_id is not None:
                allowed.add(self.eos_token_id)

            if not allowed:
                if self.eos_token_id is not None:
                    allowed = {self.eos_token_id}
                else:
                    raise RuntimeError(
                        "[ActionWordLogitsProcessor] Empty allowed-token set and no EOS token available; "
                        "cannot apply constrained decoding."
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
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
        inference_devices: Optional[List[str]] = None,  # e.g. ["cuda:0","cuda:1","cuda:2"]
    ) -> None:
        super().__init__()
        self.conv_mode = conv_mode
        self.device_str = device
        self.dtype = dtype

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

        # Precompute all token-level action sequences for constrained generation.
        self._constrained_action_sequences = self._build_constrained_action_sequences()

        # Per-env state: RGB history and pending chunk, keyed by env_id.
        # Supports num_envs > 1 for vectorised rollout collection.
        self._rgb_history: Dict[int, List[np.ndarray]] = defaultdict(list)
        self._pending_chunk: Dict[int, List] = defaultdict(list)
        # Behavior-observation snapshot used to generate the current pending chunk.
        # Needed so chunk_idx>0 transitions can be trained against the same
        # observation context that produced old log-probs during rollout.
        self._pending_chunk_rgb_snapshot: Dict[int, List[np.ndarray]] = defaultdict(list)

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
        """Clear pending actions and RGB history for *env_id*. Call on every
        episode reset.

        Also mirrors agent_uninavid.reset():
          - sets run_type = "eval" so model.generate() uses the feat_cache
          - resets the visual feature cache (feat_cache / long_feat_cache)
          - zeroes new_frames counter
        """
        self._pending_chunk[env_id].clear()
        self._rgb_history[env_id].clear()
        self._pending_chunk_rgb_snapshot[env_id].clear()
        # Reset the feat_cache on the rollout model for this env.
        rollout_idx = min(env_id, len(self._rollout_models) - 1)
        rm = self._rollout_models[rollout_idx]
        rm.config.run_type = "eval"
        rm.get_model().initialize_online_inference_nav_feat_cache()
        rm.get_model().new_frames = 0

    def _tok_action_word(self, word: str, is_first: bool) -> torch.Tensor:
        """Tokenize a single action word with the correct space prefix.

        The LLaMA tokenizer treats " left" and "left" as different tokens.
        When the model generates a space-separated sequence, every word
        except the first gets a leading space.
        """
        text = word if is_first else " " + word
        return self.tokenizer(
            text, return_tensors="pt", add_special_tokens=False
        ).input_ids[0].to(self.device_str)

    def _build_constrained_action_sequences(self) -> List[List[int]]:
        """Build all valid token-id sequences for CHUNK_SIZE actions."""
        words = list(ACTION_TOKENS.keys())
        first_tokens = {
            w: self.tokenizer(
                w, return_tensors="pt", add_special_tokens=False
            ).input_ids[0].tolist()
            for w in words
        }
        next_tokens = {
            w: self.tokenizer(
                f" {w}", return_tensors="pt", add_special_tokens=False
            ).input_ids[0].tolist()
            for w in words
        }

        sequences: List[List[int]] = [[]]
        for step in range(CHUNK_SIZE):
            table = first_tokens if step == 0 else next_tokens
            expanded: List[List[int]] = []
            for seq in sequences:
                for w in words:
                    expanded.append(seq + table[w])
            sequences = expanded
        return sequences

    def _get_eos_token_id(self, rollout_model) -> Optional[int]:
        eos_token_id = getattr(getattr(rollout_model, "generation_config", None), "eos_token_id", None)
        if isinstance(eos_token_id, (list, tuple)):
            eos_token_id = eos_token_id[0] if eos_token_id else None
        if eos_token_id is None:
            eos_token_id = self.tokenizer.eos_token_id
        return int(eos_token_id) if eos_token_id is not None else None

    def _allowed_next_tokens(
        self,
        generated_tokens: List[int],
        eos_token_id: Optional[int],
        device: torch.device,
    ) -> torch.Tensor:
        """Return token ids allowed by ActionWordLogitsProcessor semantics.

        Parameters
        ----------
        generated_tokens : list[int]
            Tokens generated after the prompt so far.
        eos_token_id : int or None
            EOS token id used by generation.
        device : torch.device

        Returns
        -------
        Tensor of allowed token ids on ``device``.
        """
        allowed: set[int] = set()
        matched_complete = False

        for seq in self._constrained_action_sequences:
            if len(generated_tokens) > len(seq):
                continue
            if seq[: len(generated_tokens)] != generated_tokens:
                continue
            if len(generated_tokens) == len(seq):
                matched_complete = True
            else:
                allowed.add(int(seq[len(generated_tokens)]))

        if matched_complete and eos_token_id is not None:
            allowed.add(int(eos_token_id))

        if not allowed and eos_token_id is not None:
            allowed.add(int(eos_token_id))

        if not allowed:
            return torch.empty(0, dtype=torch.long, device=device)

        return torch.tensor(sorted(allowed), dtype=torch.long, device=device)

    def _constrained_token_logprob_entropy(
        self,
        logits_row: torch.Tensor,
        generated_tokens: List[int],
        target_token_id: int,
        eos_token_id: Optional[int],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute log-prob and entropy on the constrained token set.

        The constraint set follows ActionWordLogitsProcessor exactly.
        """
        allowed_ids = self._allowed_next_tokens(
            generated_tokens=generated_tokens,
            eos_token_id=eos_token_id,
            device=logits_row.device,
        )

        # Empty constrained set indicates a mismatch between generated prefix
        # and constrained action-token sequences; never fall back to full vocab.
        if allowed_ids.numel() == 0:
            raise RuntimeError(
                "[policy] Empty constrained allowed-token set when computing log-prob/entropy; "
                f"generated_len={len(generated_tokens)}, target={int(target_token_id)}, "
                f"eos_token_id={eos_token_id}"
            )

        allowed_logits = torch.index_select(logits_row, dim=0, index=allowed_ids)
        allowed_log_probs = F.log_softmax(allowed_logits, dim=-1)

        target_match = (allowed_ids == int(target_token_id)).nonzero(as_tuple=False).flatten()
        if target_match.numel() == 0:
            raise RuntimeError(
                "[policy] Target token not in constrained allowed set "
                f"(target={int(target_token_id)}, generated_len={len(generated_tokens)})"
            )

        chosen_lp = allowed_log_probs[target_match[0]]
        probs = allowed_log_probs.exp()
        entropy = -(probs * allowed_log_probs).sum()
        return chosen_lp, entropy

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
        prefix_len : int  – length of the prompt tokens (without any action suffix)
        imgs : list       – processed image tensor list for model
        """
        if model is None:
            model = self.model
        if device is None:
            device = self.device_str

        qs = PROMPT_TEMPLATE.format(instruction)
        question = qs  # version without image token (for model.update_prompt)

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

        # Move special tokens to the target device (stored on CPU for multi-GPU).
        tok_vs  = self._tok_video_start.to(device)
        tok_ve  = self._tok_video_end.to(device)
        tok_is  = self._tok_image_start.to(device)
        tok_ie  = self._tok_image_end.to(device)
        tok_ns  = self._tok_nav_special.to(device)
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
        prefix_len = input_ids.shape[1]

        imgs = self._process_images(rgb_list if rgb_list else [], device=device)
        model.get_model().new_frames = len(rgb_list)
        # Strip <image> token from prompt passed to update_prompt,
        # matching agent_uninavid.py: question = prompt.replace(DEFAULT_IMAGE_TOKEN, '').replace('\n', '')
        question_for_prompt = question.replace(DEFAULT_IMAGE_TOKEN, "").replace("\n", "")
        model.update_prompt([[question_for_prompt]])

        return input_ids, prefix_len, imgs

    @torch.no_grad()
    def _fill_pending_chunk(
        self,
        input_ids: torch.Tensor,
        imgs,
        prefix_len: int,
        action_words: List[str],
        model=None,
        device: Optional[str] = None,
        env_id: int = 0,
    ) -> None:
        """Compute per-position conditional log-probs for an action-word chunk
        in a single forward pass, then populate self._pending_chunk[env_id].

        For a chunk [a0, a1] the log-probs are:
          lp0 = log p(a0 | prompt)
          lp1 = log p(a1 | prompt, a0)
        Both extracted from ONE forward pass on [prompt + a0 + a1].
        """
        if model is None:
            model = self.model
        if device is None:
            device = self.device_str

        all_tok: List[torch.Tensor] = []
        word_spans: List[Tuple[int, int]] = []
        cursor = 0
        for i, word in enumerate(action_words):
            tok = self._tok_action_word(word, is_first=(i == 0))
            word_spans.append((cursor, cursor + tok.shape[0]))
            all_tok.append(tok)
            cursor += tok.shape[0]

        # Move action tokens to the rollout device (they come from self.device_str)
        all_action_ids = torch.cat(all_tok, dim=0).to(device)
        full_ids = torch.cat(
            [input_ids[0], all_action_ids], dim=0
        ).unsqueeze(0)

        # Save and restore feat_cache / long_feat_cache around the forward pass.
        # generate() already appended the current frame to feat_cache; calling
        # model() here again with the same images would double-count that frame,
        # corrupting the rolling history used by all subsequent steps.
        # Use getattr with a sentinel so we handle the case where the cache
        # attributes have not yet been initialised (first step of first episode).
        inner = model.get_model()
        _fc_backup  = getattr(inner, 'feat_cache',      None)
        _lfc_backup = getattr(inner, 'long_feat_cache', None)
        try:
            outputs = model(full_ids, images=imgs)
        finally:
            inner.feat_cache       = _fc_backup
            inner.long_feat_cache  = _lfc_backup
        logits = outputs.logits.float()
        if not torch.isfinite(logits).all():
            nan_cnt = int(torch.isnan(logits).sum().item())
            inf_cnt = int(torch.isinf(logits).sum().item())
            raise RuntimeError(
                "[policy._fill_pending_chunk] Non-finite logits detected "
                f"(env_id={env_id}, nan={nan_cnt}, inf={inf_cnt}, "
                f"shape={tuple(logits.shape)})"
            )

        action_logits = logits[
            0,
            prefix_len - 1: prefix_len - 1 + all_action_ids.shape[0],
            :,
        ]  # (T_action, V)
        eos_token_id = self._get_eos_token_id(model)
        action_token_ids: List[int] = [int(t) for t in all_action_ids.tolist()]

        token_logprobs: List[torch.Tensor] = []
        for tok_pos, tok_id in enumerate(action_token_ids):
            lp_t, _ent_t = self._constrained_token_logprob_entropy(
                logits_row=action_logits[tok_pos],
                generated_tokens=action_token_ids[:tok_pos],
                target_token_id=tok_id,
                eos_token_id=eos_token_id,
            )
            if not torch.isfinite(lp_t):
                raise RuntimeError(
                    "[policy._fill_pending_chunk] Non-finite constrained token logprob "
                    f"(env_id={env_id}, tok_pos={tok_pos}, tok_id={tok_id})"
                )
            token_logprobs.append(lp_t)

        self._pending_chunk[env_id].clear()
        for chunk_idx, (word, (span_start, span_end)) in enumerate(
            zip(action_words, word_spans)
        ):
            action_id = ACTION_TOKENS.get(word, 0)
            lp = torch.stack(token_logprobs[span_start:span_end]).sum().item()
            self._pending_chunk[env_id].append(
                (action_id, float(lp), list(action_words), chunk_idx)
            )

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

    # ------------------------------------------------------------------
    # Forward (policy + value)
    # ------------------------------------------------------------------

    def forward_with_grad(
        self,
        obs_batch: List[Dict],
        action_ids: torch.Tensor,               # (B,) int64
        chunk_seq_words_batch: Optional[List[Optional[List[str]]]] = None,
        chunk_idx_batch: Optional[List[int]] = None,
        return_value: bool = True,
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
    ) -> Dict[str, torch.Tensor]:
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

    def _forward_single(
        self,
        obs: Dict,
        action_id: int,
        return_value: bool = True,
        chunk_seq_words: Optional[List[str]] = None,
        chunk_idx: int = 0,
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
            Full chunk generated at this step (e.g. ["forward", "left"]).
            When provided, log-prob = p(a_{chunk_idx} | obs, a_0..a_{chunk_idx-1}).
        chunk_idx : int

        Returns (logprob, entropy, value).
        """
        instruction = obs.get("instruction", "Navigate to the target object.")
        # Use stored RGB history if available (set by act() at generate time)
        rgb_for_forward = obs.get("_rgb_history") or (
            [obs["rgb"]] if obs.get("rgb") is not None else []
        )

        input_ids, prefix_len, imgs = self._build_input_ids(instruction, rgb_for_forward)

        # ---- Build causal context tokens --------------------------------
        if chunk_seq_words and len(chunk_seq_words) > 0:
            context_words = chunk_seq_words[:chunk_idx + 1]
        else:
            context_words = [ACTION_TEXT[action_id]]

        context_tok_list: List[torch.Tensor] = [
            self._tok_action_word(w, is_first=(i == 0))
            for i, w in enumerate(context_words)
        ]
        all_context = torch.cat(context_tok_list, dim=0)  # (T_ctx,)
        target_tok = context_tok_list[-1]                  # tokens for action_id
        T_ctx = all_context.shape[0]
        T_target = target_tok.shape[0]
        target_offset = T_ctx - T_target

        full_ids = torch.cat(
            [input_ids[0], all_context], dim=0
        ).unsqueeze(0)  # (1, L+T_ctx)

        outputs = self.model(
            full_ids,
            images=imgs,
            output_hidden_states=return_value,
        )
        logits = outputs.logits.float()  # (1, L+T_ctx, V)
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

        action_logits = logits[
            0,
            prefix_len - 1 + target_offset : prefix_len - 1 + target_offset + T_target,
            :,
        ]  # (T_target, V)

        eos_token_id = self._get_eos_token_id(self.model)
        all_context_ids: List[int] = [int(t) for t in all_context.tolist()]
        target_ids: List[int] = [int(t) for t in target_tok.tolist()]

        chosen_lp_terms: List[torch.Tensor] = []
        entropy_terms: List[torch.Tensor] = []
        for local_pos, tok_id in enumerate(target_ids):
            global_pos = target_offset + local_pos
            generated_before = all_context_ids[:global_pos]
            lp_t, ent_t = self._constrained_token_logprob_entropy(
                logits_row=action_logits[local_pos],
                generated_tokens=generated_before,
                target_token_id=tok_id,
                eos_token_id=eos_token_id,
            )
            chosen_lp_terms.append(lp_t)
            entropy_terms.append(ent_t)

        chosen_lp = torch.stack(chosen_lp_terms).sum()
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
        value = None
        if return_value and outputs.hidden_states is not None:
            last_hidden = outputs.hidden_states[-1]  # (1, L+T_ctx, H)
            prefix_hidden = last_hidden[0, prefix_len - 1, :].float()  # (H,)
            value = self.value_head(prefix_hidden.unsqueeze(0)).squeeze(0)
            if not torch.isfinite(value):
                raise RuntimeError(
                    "[policy._forward_single] Non-finite value head output detected "
                    f"(action_id={action_id}, chunk_idx={chunk_idx})"
                )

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
        deterministic: bool = False,
    ) -> Tuple[int, float, List[str], int]:
        """Sample one action from the policy using a 2-action chunk.

        Parameters
        ----------
        obs : dict
            Current environment observation.
        env_id : int
            Environment index (0-based).  Selects the rollout model assigned to
            that slot (GPU 0 for env 0, GPU 1 for env 1, …).
        deterministic : bool

        Returns
        -------
        action_id, log_prob, chunk_seq_words, chunk_idx
        """
        # Select rollout model and device for this env.
        rollout_idx = min(env_id, len(self._rollout_models) - 1)
        rollout_model = self._rollout_models[rollout_idx]
        rollout_dev   = self._rollout_devices[rollout_idx]

        # Accumulate current frame (always, like agent_uninavid.py)
        if obs.get("rgb") is not None:
            self._rgb_history[env_id].append(obs["rgb"])

        if self._pending_chunk[env_id]:
            # Re-attach the behavior-observation snapshot so PPO re-evaluation
            # uses the same context as rollout sampling for chunk_idx>0 actions.
            obs["_rgb_history"] = list(self._pending_chunk_rgb_snapshot[env_id])
            action_id, lp, cw, ci = self._pending_chunk[env_id].pop(0)
            if not self._pending_chunk[env_id]:
                self._pending_chunk_rgb_snapshot[env_id].clear()
            return action_id, lp, cw, ci

        # New chunk: snapshot history, call model.generate()
        rgb_snapshot = list(self._rgb_history[env_id])
        if not rgb_snapshot and obs.get("rgb") is not None:
            rgb_snapshot = [obs["rgb"]]
        self._rgb_history[env_id].clear()
        self._pending_chunk_rgb_snapshot[env_id] = list(rgb_snapshot)
        obs["_rgb_history"] = rgb_snapshot

        instruction = obs.get("instruction", "Navigate to the target object.")
        input_ids, prefix_len, imgs = self._build_input_ids(
            instruction, rgb_snapshot, model=rollout_model, device=rollout_dev
        )

        _conv_tmp = conv_templates[self.conv_mode].copy()
        _stop_str = (
            _conv_tmp.sep if _conv_tmp.sep_style != SeparatorStyle.TWO
            else _conv_tmp.sep2
        )
        _stopping_criteria = KeywordsStoppingCriteria(
            [_stop_str], self.tokenizer, input_ids
        )

        # update_prompt: strip <image> to match agent_uninavid.py exactly.
        # The NAVIGATION_IDENTIFIER substring is still present in the prompt
        # (it appears before the <image> token), so navigation branch is taken.
        _prompt_for_update = PROMPT_TEMPLATE.format(instruction).replace(DEFAULT_IMAGE_TOKEN, "").replace("\n", "")
        rollout_model.update_prompt([[_prompt_for_update]])

        output_ids = rollout_model.generate(
            input_ids=input_ids,     # keyword-only in transformers >= 4.41
            images=imgs,
            do_sample=True,
            temperature=0.2,
            max_new_tokens=1024,
            use_cache=True,
            logits_processor=[
                ActionWordLogitsProcessor(
                    valid_sequences=self._constrained_action_sequences,
                    prefix_len=prefix_len,
                    eos_token_id=self._get_eos_token_id(rollout_model),
                )
            ],
            stopping_criteria=[_stopping_criteria],
        )
        output_text = self.tokenizer.decode(
            output_ids[0, prefix_len:], skip_special_tokens=True
        ).strip()
        if output_text.endswith(_stop_str):
            output_text = output_text[:-len(_stop_str)].strip()

        # logger.info(f"[act e{env_id}] raw output: {output_text!r}")
        action_words: List[str] = []
        for action in output_text.split():
            if action in ACTION_TOKENS:
                action_words.append(action)
            if len(action_words) == CHUNK_SIZE:
                break
        if len(action_words) < CHUNK_SIZE:
            logger.warning(
                "[act e%d] fallback to stop for invalid output: %r",
                env_id,
                output_text,
            )
            action_words.extend(["stop"] * (CHUNK_SIZE - len(action_words)))

        self._fill_pending_chunk(
            input_ids, imgs, prefix_len, action_words,
            model=rollout_model, device=rollout_dev, env_id=env_id
        )

        action_id, lp, cw, ci = self._pending_chunk[env_id].pop(0)
        if not self._pending_chunk[env_id]:
            self._pending_chunk_rgb_snapshot[env_id].clear()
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
