#!/usr/bin/env bash
# Usage: bash scripts/train_rl_with_video.sh
# Run from Uni-NaVid root: cd /path/to/Uni-NaVid && bash scripts/train_rl_with_video.sh
export IMAGEIO_FFMPEG_EXE=/home/aozhou/miniconda3/envs/navid_eval/bin/ffmpeg
export LD_LIBRARY_PATH=/home/aozhou/miniconda3/pkgs/libiconv-1.16-h5eee18b_3/lib:$LD_LIBRARY_PATH
export HF_ENDPOINT=https://hf-mirror.com
export http_proxy=''

# Headless rendering: use EGL so habitat-sim works without an X display.
# PYOPENGL_PLATFORM=egl is the standard fix for habitat-sim 0.2.x on headless servers.
export HABITAT_SIM_HEADLESS=1
export PYOPENGL_PLATFORM=egl
export EGL_VISIBLE_DEVICES=2          # Render on physical GPU 2 (same as rollout GPU)
export MAGNUM_LOG=quiet
export MAGNUM_GPU_VALIDATION=OFF
unset DISPLAY

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UNINAVID_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
RL_DIR="${UNINAVID_DIR}/rl"

# ---- GPU assignment ----------------------------------------------------------
# Use two visible GPUs for training/rollout. Habitat subprocess envs assign
# EGL devices round-robin across these visible GPUs; policy inference models
# are controlled separately by INFERENCE_DEVICES.
# Reordering CUDA_VISIBLE_DEVICES remaps logical ids:
#   logical cuda:0 -> physical GPU 0 (training)
#   logical cuda:1 -> physical GPU 1 (rollout)
export CUDA_VISIBLE_DEVICES=0,1
NUM_ENVS=2
INFERENCE_DEVICES="[\"cuda:1\"]"  # env1+ share rollout model(s), excluding training cuda:0

# ---- model -------------------------------------------------------------------
PREV_MODEL="/mnt/sda/shixiongbo/model_zoo/uninavid-7b-full-224-video-fps-1-grid-2"
SAVE_DIR="${RL_DIR}/runs/rl-exp2-lora"

# ---- environment -------------------------------------------------------------
HABITAT_CONFIG="${RL_DIR}/configs/objectnav_hm3d.yaml"
MAX_ENV_STEPS=250            # max primitive actions per episode

# ---- precision (gradient checkpointing is always on; see rl_policy.py) ------
# To switch to bf16: edit rl_default.yaml  model.dtype: bfloat16
# TF32 is always enabled in train_rl.py for A100/H100 speedup.

# ---- PPO core ----------------------------------------------------------------
LEARNING_RATE=1e-6
MINI_BATCH_SIZE=4            # transitions per gradient step
GRAD_ACCUM_STEPS=16           # effective batch = MINI_BATCH_SIZE * GRAD_ACCUM_STEPS
PPO_EPOCHS=2                 # SGD passes per rollout
ROLLOUT_STEPS=256              # transitions collected before each PPO update  (set to 8 for quick testing; use 256 for real training)
TOTAL_UPDATES=200           # total outer PPO iterations
WARMUP_STEPS=480

# ---- PPO clip / loss weights -------------------------------------------------
CLIP_EPS=0.1
ENTROPY_COEF=0.05
VALUE_COEF=0.5
MAX_GRAD_NORM=1.0

# ---- discount / GAE ----------------------------------------------------------
GAMMA=0.99
GAE_LAMBDA=0.95

# ---- checkpointing / logging -------------------------------------------------
SAVE_INTERVAL=20              # save LoRA checkpoint every N PPO updates (for testing; use 100 for training)
SAVE_LIMIT=5                  # max saved update_XXXXX checkpoints (FIFO)
LOG_INTERVAL=1               # print stats every N PPO updates

# ---- video recording ---------------------------------------------------------
VIDEO_DIR="${SAVE_DIR}/videos"
VIDEO_SAVE_INTERVAL=10       # record every N completed episodes
VIDEO_FPS=5
VIDEO_FRAME_WIDTH=960
VIDEO_FRAME_HEIGHT=480

# ---- BLIP2 server ------------------------------------------------------------
VLFM_DIR="$(cd "${SCRIPT_DIR}/../../vlfm" && pwd)"
BLIP2ITM_PORT=12182
BLIP2ITM_HOST=${BLIP2ITM_HOST:-127.0.0.1}
BLIP2ITM_LOG="${SAVE_DIR}/blip2itm.log"
BLIP2ITM_STARTUP_TIMEOUT_SEC=${BLIP2ITM_STARTUP_TIMEOUT_SEC:-90}

# ==============================================================================
mkdir -p "${SAVE_DIR}" "${VIDEO_DIR}"

# ---------- BLIP2 server lifecycle --------------------------------------------
BLIP2ITM_PID=""

cleanup() {
  # Kill the background service if it's still running.
	if [ -n "${BLIP2ITM_PID:-}" ] && kill -0 "${BLIP2ITM_PID}" 2>/dev/null; then
		echo "[submit.sh] Stopping blip2itm PID=${BLIP2ITM_PID}"
		kill "${BLIP2ITM_PID}" 2>/dev/null || true
		wait "${BLIP2ITM_PID}" 2>/dev/null || true
	fi
}
trap cleanup EXIT INT TERM

echo "[train_rl] Starting BLIP2ITM server on port ${BLIP2ITM_PORT} ..."
PYTHONPATH="${VLFM_DIR}:${PYTHONPATH:-}" \
    CUDA_VISIBLE_DEVICES=${BLIP2ITM_CUDA_VISIBLE_DEVICES:-2} \
    python -m vlfm.vlm.blip2itm --port "${BLIP2ITM_PORT}" \
    > "${BLIP2ITM_LOG}" 2>&1 &
BLIP2ITM_PID=$!

# Wait until the server is accepting connections (up to BLIP2ITM_STARTUP_TIMEOUT_SEC)
echo "[train_rl] Waiting for BLIP2ITM server to become ready ..."
deadline=$(( $(date +%s) + BLIP2ITM_STARTUP_TIMEOUT_SEC ))
while true; do
    # If process died, fail fast.
    if ! kill -0 "${BLIP2ITM_PID}" 2>/dev/null; then
        echo "[train_rl] ERROR: BLIP2ITM server exited unexpectedly. Check ${BLIP2ITM_LOG}"
        exit 1
    fi

    # Check if port is accepting connections.
    if (echo >"/dev/tcp/${BLIP2ITM_HOST}/${BLIP2ITM_PORT}") >/dev/null 2>&1; then
        echo "[train_rl] BLIP2ITM server ready (port ${BLIP2ITM_PORT} is open)."
        break
    fi

    if [ "$(date +%s)" -ge "${deadline}" ]; then
        echo "[train_rl] ERROR: Timeout waiting for BLIP2ITM to listen on ${BLIP2ITM_HOST}:${BLIP2ITM_PORT}. Check ${BLIP2ITM_LOG}"
        exit 1
    fi

    sleep 1
done

# Export so child processes (and the training code) can find it
export BLIP2ITM_PORT

# ------------------------------------------------------------------------------
python "${RL_DIR}/train_rl.py" \
    --config         "${RL_DIR}/configs/rl_default.yaml" \
    --model-path     "${PREV_MODEL}" \
    --habitat-config "${HABITAT_CONFIG}" \
    --save-dir       "${SAVE_DIR}" \
    --device         cuda:0 \
    --seed           42 \
    --set env.max_steps=${MAX_ENV_STEPS} \
    --set ppo.lr=${LEARNING_RATE} \
    --set ppo.mini_batch_size=${MINI_BATCH_SIZE} \
    --set ppo.grad_accum_steps=${GRAD_ACCUM_STEPS} \
    --set ppo.ppo_epochs=${PPO_EPOCHS} \
    --set ppo.rollout_steps=${ROLLOUT_STEPS} \
    --set ppo.total_updates=${TOTAL_UPDATES} \
    --set ppo.warmup_steps=${WARMUP_STEPS} \
    --set ppo.clip_eps=${CLIP_EPS} \
    --set ppo.entropy_coef=${ENTROPY_COEF} \
    --set ppo.value_coef=${VALUE_COEF} \
    --set ppo.max_grad_norm=${MAX_GRAD_NORM} \
    --set ppo.gamma=${GAMMA} \
    --set ppo.gae_lambda=${GAE_LAMBDA} \
    --set ppo.save_interval=${SAVE_INTERVAL} \
    --set ppo.save_limit=${SAVE_LIMIT} \
    --set ppo.log_interval=${LOG_INTERVAL} \
    --set env.num_envs=${NUM_ENVS} \
    --set env.shard_episodes=true \
    --set model.inference_devices="${INFERENCE_DEVICES}" \
    --set video.save_dir="${VIDEO_DIR}" \
    --set video.save_interval=${VIDEO_SAVE_INTERVAL} \
    --set video.fps=${VIDEO_FPS} \
    --set video.frame_width=${VIDEO_FRAME_WIDTH} \
    --set video.frame_height=${VIDEO_FRAME_HEIGHT} \
    2>${SAVE_DIR}/err.log | tee -a "${SAVE_DIR}/training.log"
