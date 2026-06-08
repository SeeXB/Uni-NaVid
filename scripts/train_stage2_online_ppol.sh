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

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}
NUM_ENVS=${NUM_ENVS:-1}
INFERENCE_DEVICES="${INFERENCE_DEVICES:-null}"
DEEPSPEED_BIN="${DEEPSPEED_BIN:-deepspeed}"
DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-${DEEPSPEED_CONFIG_DEFAULT}}"
DEEPSPEED_MASTER_PORT="${DEEPSPEED_MASTER_PORT:-29612}"

PREV_MODEL="${PREV_MODEL:-${RL_DIR}/runs/stage1-offline-iql/final}"
SAVE_DIR="${SAVE_DIR:-${RL_DIR}/runs/stage2-online-ppol}"
HABITAT_CONFIG="${HABITAT_CONFIG:-${RL_DIR}/configs/objectnav_hm3d.yaml}"
STAGE2_CONFIG="${STAGE2_CONFIG:-${RL_DIR}/configs/rl_default.yaml}"

VIDEO_DIR="${SAVE_DIR}/videos"
mkdir -p "${SAVE_DIR}" "${VIDEO_DIR}"

VLFM_DIR="$(cd "${SCRIPT_DIR}/../../vlfm" && pwd)"
BLIP2ITM_PORT=${BLIP2ITM_PORT:-12182}
BLIP2ITM_HOST=${BLIP2ITM_HOST:-127.0.0.1}
BLIP2ITM_LOG="${SAVE_DIR}/blip2itm.log"
BLIP2ITM_STARTUP_TIMEOUT_SEC=${BLIP2ITM_STARTUP_TIMEOUT_SEC:-90}
BLIP2ITM_PID=""

cleanup() {
  if [ -n "${BLIP2ITM_PID:-}" ] && kill -0 "${BLIP2ITM_PID}" 2>/dev/null; then
    kill "${BLIP2ITM_PID}" 2>/dev/null || true
    wait "${BLIP2ITM_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

PYTHONPATH="${VLFM_DIR}:${PYTHONPATH:-}" \
  CUDA_VISIBLE_DEVICES=${BLIP2ITM_CUDA_VISIBLE_DEVICES:-1} \
  python -m vlfm.vlm.blip2itm --port "${BLIP2ITM_PORT}" \
  > "${BLIP2ITM_LOG}" 2>&1 &
BLIP2ITM_PID=$!

deadline=$(( $(date +%s) + BLIP2ITM_STARTUP_TIMEOUT_SEC ))
while true; do
  if ! kill -0 "${BLIP2ITM_PID}" 2>/dev/null; then
    echo "[stage2] BLIP2ITM exited unexpectedly. Check ${BLIP2ITM_LOG}"
    exit 1
  fi
  if (echo >"/dev/tcp/${BLIP2ITM_HOST}/${BLIP2ITM_PORT}") >/dev/null 2>&1; then
    break
  fi
  if [ "$(date +%s)" -ge "${deadline}" ]; then
    echo "[stage2] Timeout waiting for BLIP2ITM on ${BLIP2ITM_HOST}:${BLIP2ITM_PORT}"
    exit 1
  fi
  sleep 1
done
export BLIP2ITM_PORT

"${DEEPSPEED_BIN}" \
    --no_local_rank \
    --master_port "${DEEPSPEED_MASTER_PORT}" \
    "${RL_DIR}/train_rl.py" \
    --config "${STAGE2_CONFIG}" \
    --model-path "${PREV_MODEL}" \
    --habitat-config "${HABITAT_CONFIG}" \
    --save-dir "${SAVE_DIR}" \
    --device cuda:0 \
    --seed 42 \
    --set env.num_envs=${NUM_ENVS} \
    --set env.shard_episodes=true \
    --set model.inference_devices="${INFERENCE_DEVICES}" \
    --set ppo.use_deepspeed=true \
    --set ppo.deepspeed_config="${DEEPSPEED_CONFIG}" \
    --set video.save_dir="${VIDEO_DIR}" \
    --set video.save_interval=10 \
    --set video.fps=5 \
    --set video.frame_width=960 \
    --set video.frame_height=480 \
    2>"${SAVE_DIR}/err.log" | tee -a "${SAVE_DIR}/training.log"
