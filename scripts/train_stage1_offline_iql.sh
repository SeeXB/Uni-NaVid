#!/usr/bin/env bash
set -euo pipefail

export IMAGEIO_FFMPEG_EXE=/home/aozhou/miniconda3/envs/navid_eval/bin/ffmpeg
export LD_LIBRARY_PATH=/home/aozhou/miniconda3/pkgs/libiconv-1.16-h5eee18b_3/lib:$LD_LIBRARY_PATH
export HF_ENDPOINT=https://hf-mirror.com
export http_proxy=''
export HABITAT_SIM_HEADLESS=1
export PYOPENGL_PLATFORM=egl
export EGL_VISIBLE_DEVICES=${EGL_VISIBLE_DEVICES:-1}
export MAGNUM_LOG=quiet
export MAGNUM_GPU_VALIDATION=OFF
unset DISPLAY

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UNINAVID_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
RL_DIR="${UNINAVID_DIR}/rl"
DEEPSPEED_CONFIG_DEFAULT="${SCRIPT_DIR}/zero2.json"

export CUDA_VISIBLE_DEVICES=1

PREV_MODEL="${PREV_MODEL:-/mnt/sda/shixiongbo/model_zoo/uninavid-7b-full-224-video-fps-1-grid-2}"
OFFLINE_DATA_DIR="${OFFLINE_DATA_DIR:-/mnt/sda/shixiongbo/offline_data}"
SAVE_DIR="${SAVE_DIR:-${RL_DIR}/runs/stage1-offline-iql}"
COLLECT_HABITAT_CONFIG="${COLLECT_HABITAT_CONFIG:-${RL_DIR}/configs/objectnav_hm3d_collect.yaml}"
EVAL_HABITAT_CONFIG="${EVAL_HABITAT_CONFIG:-${RL_DIR}/configs/objectnav_hm3d_val.yaml}"
STAGE1_CONFIG="${STAGE1_CONFIG:-${RL_DIR}/configs/rl_stage1_offline.yaml}"
DEVICE="${DEVICE:-cuda:0}"
VLFM_DIR="$(cd "${SCRIPT_DIR}/../../vlfm" && pwd)"
BLIP2ITM_PORT=${BLIP2ITM_PORT:-12182}
BLIP2ITM_HOST=${BLIP2ITM_HOST:-127.0.0.1}
BLIP2ITM_STARTUP_TIMEOUT_SEC=${BLIP2ITM_STARTUP_TIMEOUT_SEC:-90}
DEEPSPEED_BIN="${DEEPSPEED_BIN:-deepspeed}"
DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-${DEEPSPEED_CONFIG_DEFAULT}}"
DEEPSPEED_MASTER_PORT="${DEEPSPEED_MASTER_PORT:-29611}"

mkdir -p "${SAVE_DIR}"

export BLIP2ITM_PORT
export BLIP2ITM_HOST
export BLIP2ITM_STARTUP_TIMEOUT_SEC
export BLIP2ITM_CUDA_VISIBLE_DEVICES=${BLIP2ITM_CUDA_VISIBLE_DEVICES:-1}

"${DEEPSPEED_BIN}" \
    --no_local_rank \
    --master_port "${DEEPSPEED_MASTER_PORT}" \
    "${RL_DIR}/train_offline_stage1.py" \
    --config "${STAGE1_CONFIG}" \
    --model-path "${PREV_MODEL}" \
    --habitat-collect-config "${COLLECT_HABITAT_CONFIG}" \
    --habitat-eval-config "${EVAL_HABITAT_CONFIG}" \
    --offline-data-dir "${OFFLINE_DATA_DIR}" \
    --save-dir "${SAVE_DIR}" \
    --device "${DEVICE}" \
    --seed 42 \
    --set offline.use_deepspeed=true \
    --set offline.deepspeed_config="${DEEPSPEED_CONFIG}" \
    2>"${SAVE_DIR}/err.log" | tee -a "${SAVE_DIR}/training.log"
