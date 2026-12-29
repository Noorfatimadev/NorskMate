#!/bin/bash
#SBATCH --job-name=scaling-d3
#SBATCH --account=nn12345k
#SBATCH --partition=accel
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=8
#SBATCH --ntasks-per-node=4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --mem-per-gpu=48G
#SBATCH --output logs/%j.out
#SBATCH --error logs/%j.err

# This is a slurm script for training generative models on Olivia using
# Megatron-LM pretrain_gpt.py. This script defines defaults for
# training a Qwen3 dense-like model and is intended to be reasonably
# easily modified for other model sizes by editing the variables
# defined in the "MODEL AND PRETRAINING CONFIGURATION" section below.
#
# Note that while the script defines default arguments for sbatch
# in the #SBATCH comments above, you can override any of these on the
# command line. For example, by default the job uses 8 nodes, but to run on 4 nodes:
#
#    sbatch --nodes 4 ./train_llm.sh [...]

# With --nodes 8 on Olivia
# - elapsed time per iteration (ms): ~540
# - throughput per GPU (TFLOP/s/GPU): ~339
# - Tokens per second per GPU (Tok/s/GPU): ~40000
# - Time to 10BT: ~3h
# - Total GPUh to 10BT: ~256 GH200 hours

######################################################################
#
# ENVIRONMENT SETUP AND GENERAL CONFIGURATION
#
# This section of the script sets up the execution environment (logs,
# container, etc.) and configuration that is independent of the model
# or pretraining setup. It should generally not be necessary to edit
# this section, and you may wish to double-check that you understand
# what you are doing before you do.
#
######################################################################

# Scaling experiment model size.
MODEL_SIZE=${1:-}
case "$MODEL_SIZE" in
    100m|200m|400m|800m) ;;
    *)
        echo "Usage: $0 {100m|200m|400m|800m}"
        exit 1
        ;;
esac

# If this script is run without sbatch, invoke with sbatch here. This
# also gives us an opportunity to make sure logs/ exists. (If the
# directory where --output and/or --error are directed to doesn't
# exist, the run may fail silently.)
if [ -z $SLURM_JOB_ID ]; then
    mkdir -p logs
    sbatch "$0" "$@"
    exit
fi

# Set proxy settings for HTTP and HTTPS traffic
export http_proxy=http://10.63.2.48:3128/
export https_proxy=http://10.63.2.48:3128/

echo "--Node: $(hostname)"

# Load the libfabric modules for internode GPU communication:
# See https://documentation.sigma2.no/hpc_machines/olivia/nccl.html

module load NRIS/GPU
module load libfabric/2.3.1-GCCcore-14.3.0-CUDA-13.0.0
module load aws-ofi-nccl/1.19.1-GCCcore-14.3.0-CUDA-13.0.0
module list


# Bash "strict mode"
# (see http://redsymbol.net/articles/unofficial-bash-strict-mode/)
set -euo pipefail

# Megatron-LM base directory. Run this script from this directory
MEGATRON_DIR="."

# When slurm reschedules a job that ended on node failure, it will run
# with the same job ID, clobbering the original logs. Rename the logs
# and include timestamp to avoid this.
timestamp=$(date +"%Y-%m-%d_%H-%M-%S")
logfile_basename="${SLURM_JOB_NAME}-${SLURM_JOBID}-${timestamp}"
mv -f "logs/${SLURM_JOBID}.out" "logs/${logfile_basename}.out"
mv -f "logs/${SLURM_JOBID}.err" "logs/${logfile_basename}.err"

# Check if this is a restared run and if so, print the failure
# events/reasons for failed nodes. (This relies on "logs/latest.err"
# pointing to the error log of the failed run.)
if [[ -v SLURM_RESTART_COUNT ]]; then
    failed_node=$(grep 'Node failure' logs/latest.err | awk '{print $NF}')
    if [[ -z ${failed_node:+x} ]]; then
        echo "RUN RESTARTED but no node failure logged"
    else
        failed_node="${failed_node//$'\n'/ }"
        echo "RUN RESTARTED AFTER FAILURE OF NODE(s) $failed_node. Reason:"
        sacctmgr show event where node="$failed_node" format="NodeName,TimeStart,TimeEnd,State,Reason%100"
    fi
fi

# Symlink logs/latest.out and logs/latest.err for convenience and to
# support the above check.
ln -sf "${logfile_basename}.out" "logs/latest.out"
ln -sf "${logfile_basename}.err" "logs/latest.err"

# Dedicated container with most of what we need for LLM training
CONTAINER=/cluster/projects/nn12345k/containers/megatron17_pytorch2.11_py3.12_arm.sif

# Some peculiarities of NVIDIA containers
export SINGULARITYENV_TRITON_LIBCUDA_PATH="/usr/local/cuda/compat/lib.real"
export APPTAINERENV_TRITON_LIBCUDA_PATH="/usr/local/cuda/compat/lib.real"

# Directories to map into container
BIND_DIRS="/cluster/,/usr/lib64/,/sys/"

# Avoid conflicts with $HOME/.local
export PYTHONUSERBASE=""

# Mask to bind tasks to CPUs for one thread per core (apparently not needed for GH200)
#c="fe"
#BIND_MASK="0x${c}000000000000,0x${c}00000000000000,0x${c}0000,0x${c}000000,0x${c},0x${c}00,0x${c}00000000,0x${c}0000000000"

# PATHS
BASE_DIR="$SLURM_SUBMIT_DIR"
OUTPUT_DIR=/cluster/work/projects/nn12345k/$USER/scaling_d3/${MODEL_SIZE}
CHECKPOINT_PATH="$OUTPUT_DIR/checkpoints"
TENSORBOARD_DIR="$OUTPUT_DIR/tensorboard/$SLURM_JOB_NAME-$SLURM_JOBID"
WANDB_DIR="$OUTPUT_DIR/wandb"

mkdir -p "$CHECKPOINT_PATH"    # This needs to exist

# WEIGHTS & BIASES CONFIG
WANDB_PROJECT="IN5640"
WANDB_EXP_NAME="scaling-d3-${MODEL_SIZE}"

# Script that is used to launch on GPU nodes
LAUNCH_SCRIPT="$BASE_DIR/launch.sh"

# Needed for sequence paralellism
# (see https://github.com/NVIDIA/Megatron-LM/issues/533)
export CUDA_DEVICE_MAX_CONNECTIONS=1

# DISTRIBUTED ARGS
# These are used by torch.distributed to allow the different processes
# to find each other. Note that RANK and LOCAL_RANK are also expected,
# but can only be set in the launcher script as the values are
# specific to the process.
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=9999    # TODO add in job ID
export WORLD_SIZE=$SLURM_NTASKS    # Note: only valid if ntasks==ngpus

# OMP THREADING
export OMP_NUM_THREADS=2    # OMP_NUM_THREADS=1 is the safe option
export HSA_ENABLE_SDMA=0

# This setting is reported to provide a performance improvement
# (https://arxiv.org/pdf/2408.14090v1)
export NCCL_NCHANNELS_PER_PEER=32

# Recommended in https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook#gpu-to-gpu-internode-communication
export NCCL_NCHANNELS_PER_NET_PEER=2

# Set network plugins to be used by NCCL
export NCCL_NET_PLUGIN=/opt/aws-ofi-nccl/lib/libnccl-net-ofi.so

#export NCCL_SOCKET_IFNAME=hsn0,hsn1,hsn2,hsn3
#export NCCL_NET_GDR_LEVEL=PHB
#export NCCL_DMABUF_ENABLE=1
#export HSA_FORCE_FINE_GRAIN_PCIE=1

# Disable LL128 protocol as per https://documentation.sigma2.no/hpc_machines/olivia/nccl.html
export NCCL_PROTO=^LL128

# DEBUGGING, INCREASE VERBOSITY IN LOGS
export PYTHONWARNINGS=ignore
# export TORCH_SHOW_CPP_STACKTRACES=1
export NCCL_DEBUG=INFO
# export NCCL_DEBUG_SUBSYS=ALL
# export NCCL_DEBUG_FILE=$OUTPUT_DIR/nccl-debug-${SLURM_JOB_NAME}-${SLURM_JOBID}.log #Move verbose nccl logging to its own file
export NVTE_DEBUG=0
export NVTE_DEBUG_LEVEL=0

######################################################################
#
# MODEL AND PRETRAINING CONFIGURATION
#
# This section sets variables that define the model and pretraining
# configuration. These mostly correspond to command-line arguments to
# Megatron-LM/pretrain_gpt.py, and when they do, the names should
# match (e.g. the variable $GLOBAL_BATCH_SIZE gets passed as
# --global-batch-size). This script is intended to be configurable by
# redefining these variables.
#
######################################################################

# DATA
DATA_ROOT=/cluster/work/projects/nn12345k/noorfa/norskmate_corpus/v1_train10B_megatron_32k

# Example data mixture (per file):
# D3 10B-word training subset (issue #9); weight of each shard = its size in tokens (natural mixture, ~58% NO / 42% EN tokens)
DATA_PATH="$(for f in $DATA_ROOT/*/*_text_document.bin; do case $f in *valid*) continue;; esac; echo -n "$(( $(stat -c %s $f) / 2 )) ${f%.bin} "; done)"

DATA_CACHE_PATH=/cluster/work/projects/nn12345k/$USER/data_cache_d3
TOKENIZER_MODEL=/cluster/work/projects/nn12345k/<user>/tokenizers/nob_eng_bpe_32k

# MODEL
case "$MODEL_SIZE" in
    100m)
        NUM_LAYERS=18; HIDDEN_SIZE=512;  FFN_HIDDEN_SIZE=2048; NUM_ATTENTION_HEADS=8;  NUM_QUERY_GROUPS=4; TRAIN_TOKENS=1_000_000_000 ;;
    200m)
        NUM_LAYERS=20; HIDDEN_SIZE=768;  FFN_HIDDEN_SIZE=2304; NUM_ATTENTION_HEADS=12; NUM_QUERY_GROUPS=6; TRAIN_TOKENS=2_000_000_000 ;;
    400m)
        NUM_LAYERS=26; HIDDEN_SIZE=1024; FFN_HIDDEN_SIZE=2560; NUM_ATTENTION_HEADS=16; NUM_QUERY_GROUPS=8; TRAIN_TOKENS=4_000_000_000 ;;
    800m)
        NUM_LAYERS=32; HIDDEN_SIZE=1280; FFN_HIDDEN_SIZE=4096; NUM_ATTENTION_HEADS=16; NUM_QUERY_GROUPS=8; TRAIN_TOKENS=8_000_000_000 ;;
esac
TIE_WORD_EMBEDDINGS=1
INIT_METHOD_STD=0.02
SEQ_LENGTH=4096
ROTARY_BASE=10000    # Default, recommend larger for higher seq len
KV_CHANNELS=128    # hidden_size // num_attention_heads by default

# PARALLELISM
PIPELINE_MODEL_PARALLEL_SIZE=1
TENSOR_MODEL_PARALLEL_SIZE=1
CONTEXT_PARALLEL_SIZE=1
NUM_LAYERS_PER_VIRTUAL_PIPELINE_STAGE=1
PROFILE=0

# OPTIMIZER
ADAM_BETA1=0.9
ADAM_BETA2=0.95
ADAM_EPS=1e-8
LR=0.001
MIN_LR=0
WARMUP_FRACTION=1/20
COOLDOWN_FRACTION=1/5
CLIP_GRAD=1.0
WEIGHT_DECAY=0.1    # match scaling law setup

# TRAINING
FSDP=0
GLOBAL_BATCH_SIZE=128
MICRO_BATCH_SIZE=4
RECOMPUTATION=0
# TRAIN_TOKENS is set by MODEL_SIZE above

# SAVING AND EVALUATION
LOG_INTERVAL=1
SAVE_INTERVAL=191
EVAL_INTERVAL=2000
EVAL_ITERS=100

######################################################################
#
# DERIVED CONFIGURATION SETTINGS
#
# The following settings are derived from the configuration above.
# Do set these directly, as they will be overwritten here.
#
######################################################################

# Check that variables are not set (sanity)
confirm_unset() {
    local varname="$1"
    if [ -n "${!varname+x}" ]; then
	echo "Error: variable '$varname' should not be set." >&2
	exit 1
    fi
}
confirm_unset "TRAIN_ITERS"
confirm_unset "LR_DECAY_ITERS"
confirm_unset "LR_WSD_DECAY_ITERS"

divide_rounding_up() {
    echo $((($1+$2-1)/$2))
}

# Calculate TRAIN_ITERS from TRAIN_TOKENS
TRAIN_TOKENS=${TRAIN_TOKENS//_}    # drop "_" for bash math
ITER_TOKENS=$((SEQ_LENGTH * GLOBAL_BATCH_SIZE))
TRAIN_ITERS=$(divide_rounding_up $TRAIN_TOKENS $ITER_TOKENS)

LR_WARMUP_ITERS=$((TRAIN_ITERS*${WARMUP_FRACTION}))

# Set LR_WSD_DECAY_ITERS based on COOLDOWN_FRACTION
LR_WSD_DECAY_ITERS=$((TRAIN_ITERS*${COOLDOWN_FRACTION}))

# LR_DECAY_ITERS is simply set to TRAIN_ITERS
LR_DECAY_ITERS=$TRAIN_ITERS

######################################################################
#
# BUILDING COMMAND-LINE ARGUMENTS
#
# The following builds the command-line arguments for
# Megatron-LM/pretrain_gpt.py based on the variables defined above
# (and optionally in any config given to the script). Note that some
# arguments that are not expected to vary are hard-coded here.
#
######################################################################

DATA_ARGS=(
    --data-path "$DATA_PATH"
    --data-cache-path "$DATA_CACHE_PATH"
    --split 99,1,0
    --tokenizer-type HuggingFaceTokenizer
    --tokenizer-model "$TOKENIZER_MODEL"
    --make-vocab-size-divisible-by 128
    --dataloader-type cyclic
    --num-workers 2   # Some issues with this, lower values are safer
)

MODEL_ARGS=(
    --num-layers $NUM_LAYERS
    --hidden-size $HIDDEN_SIZE
    --ffn-hidden-size $FFN_HIDDEN_SIZE
    --num-attention-heads $NUM_ATTENTION_HEADS
)

if [ "$NUM_QUERY_GROUPS" != "$NUM_ATTENTION_HEADS" ]; then
    MODEL_ARGS+=(
        --group-query-attention
        --num-query-groups $NUM_QUERY_GROUPS
    )
fi

if [ "$TIE_WORD_EMBEDDINGS" = "0" ]; then
    MODEL_ARGS+=(
	--untie-embeddings-and-output-weights
    )
fi

if [ "$FSDP" = "1" ]; then
    PARALLEL_ARGS=(
	--use-torch-fsdp2
    )
else
    PARALLEL_ARGS=(
	--tensor-model-parallel-size $TENSOR_MODEL_PARALLEL_SIZE
	--pipeline-model-parallel-size $PIPELINE_MODEL_PARALLEL_SIZE
	--context-parallel-size $CONTEXT_PARALLEL_SIZE
	--sequence-parallel
	--use-distributed-optimizer
    )
fi

if [ "$PROFILE" = "1" ]; then
    PROFILE_ARGS=(
	--use-pytorch-profiler
	--profile-ranks 0
	--profile-step-start 5
	--profile-step-end 7
    )
else
    PROFILE_ARGS=()
fi

MODEL_ARGS+=(
    --use-flash-attn
    --max-position-embeddings $SEQ_LENGTH
    --seq-length $SEQ_LENGTH
    --position-embedding-type rope
    --rotary-base $ROTARY_BASE
    --kv-channels $KV_CHANNELS
    --disable-bias-linear
    --init-method-std $INIT_METHOD_STD
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --normalization RMSNorm
    --qk-layernorm
    --micro-batch-size $MICRO_BATCH_SIZE
    --global-batch-size $GLOBAL_BATCH_SIZE
    --train-iters $TRAIN_ITERS
    --bf16
    --swiglu
    --no-masked-softmax-fusion
    --no-gradient-accumulation-fusion
    --no-bias-dropout-fusion
    --distributed-timeout-minutes 10
    --overlap-grad-reduce
)

OPTIMIZER_ARGS=(
    --optimizer adam
    --adam-beta1 $ADAM_BETA1
    --adam-beta2 $ADAM_BETA2
    --adam-eps $ADAM_EPS
    --lr $LR
    --min-lr $MIN_LR
    --lr-decay-style "WSD"
    --lr-wsd-decay-style "linear"
    --lr-warmup-iters $LR_WARMUP_ITERS
    --lr-decay-iters $LR_DECAY_ITERS
    --lr-wsd-decay-iters $LR_WSD_DECAY_ITERS
    --clip-grad $CLIP_GRAD
    --weight-decay $WEIGHT_DECAY
)

OUTPUT_ARGS=(
    --eval-interval $EVAL_INTERVAL
    --eval-iters $EVAL_ITERS
    --tensorboard-dir "$TENSORBOARD_DIR"
    --tensorboard-queue-size 5
    --wandb-project "$WANDB_PROJECT"
    --wandb-exp-name "$WANDB_EXP_NAME"
    --wandb-save-dir "$WANDB_DIR"
    --log-throughput
    --log-progress
    --log-timers-to-tensorboard
    --log-interval $LOG_INTERVAL
)

# Interleaved pipeline scheduling is only possible with pipeline
# parallel degree > 1.
if [ $PIPELINE_MODEL_PARALLEL_SIZE -gt 1 ] && [ $NUM_LAYERS_PER_VIRTUAL_PIPELINE_STAGE -gt 1 ]; then
    PARALLEL_ARGS+=(
	--num-layers-per-virtual-pipeline-stage $NUM_LAYERS_PER_VIRTUAL_PIPELINE_STAGE
    )
fi

if [ "$RECOMPUTATION" = "1" ]; then
    MODEL_ARGS+=(
	--recompute-activations
	--recompute-granularity selective
    )
fi

CHECKPOINT_ARGS=(
    --ckpt-format torch_dist
#     --async-save    # not tested after updating to torch_dist
    --load "$CHECKPOINT_PATH"
    --save "$CHECKPOINT_PATH"
    --save-interval $SAVE_INTERVAL
)

COMMAND=" \
    $MEGATRON_DIR/pretrain_gpt.py \
    "${MODEL_ARGS[@]}" \
    "${OPTIMIZER_ARGS[@]}" \
    "${PARALLEL_ARGS[@]}" \
    "${OUTPUT_ARGS[@]}" \
    "${CHECKPOINT_ARGS[@]}" \
    "${DATA_ARGS[@]}" \
    "${PROFILE_ARGS[@]}" \
"

# Wandb logging for this run (online or offline):
srun apptainer exec --nv -B "$BASE_DIR" -B "$BIND_DIRS" "$CONTAINER" wandb offline
######################################################################
#
# Run the command through the launch script with srun.
# Note that any node-specific setup needs to go into the launch script.
#
######################################################################

echo '============= COMMAND: ============='
echo "$COMMAND"
echo '===================================='

echo "START $SLURM_JOBID: $(date)"
echo "SLURM_NNODES: $SLURM_NNODES"
echo "SLURM_CPUS_PER_TASK: $SLURM_CPUS_PER_TASK"

srun --label apptainer exec --nv --add-caps SYS_NICE \
    -B "$BASE_DIR" \
    -B "$BIND_DIRS" \
    -B $EBROOTAWSMINOFIMINNCCL:/opt/aws-ofi-nccl \
    -B $EBROOTLIBFABRIC:/opt/libfabric \
    "$CONTAINER" \
    "$LAUNCH_SCRIPT" \
    $COMMAND

echo "END $SLURM_JOBID: $(date)"
