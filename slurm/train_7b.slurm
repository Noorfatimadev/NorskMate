
#!/bin/bash
#SBATCH --job-name=YoYoMa
#SBATCH --account=nn12345k
#SBATCH --partition=accel
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=8
#SBATCH --ntasks-per-node=4
#SBATCH --nodes=2
#SBATCH --gpus-per-node=4
#SBATCH --mem-per-gpu=48G
#SBATCH --output logs/%j.out
#SBATCH --error logs/%j.err

EXIT_DURATION_MINS=$((24 * 60 - 10))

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

# Original script throughput estimates were for a smaller model.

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

# If this script is run without sbatch, invoke with sbatch here. This
# also gives us an opportunity to make sure logs/ exists. (If the
# directory where --output and/or --error are directed to doesn't
# exist, the run may fail silently.)
if [ -z "${SLURM_JOB_ID:-}" ]; then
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
if [[ -n "${SLURM_RESTART_COUNT:-}" ]]; then
    failed_node=$(grep 'Node failure' logs/latest.err 2>/dev/null | awk '{print $NF}' || true)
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
OUTPUT_DIR=/cluster/work/projects/nn12345k/$USER/megaton_models/7b  # Verify storage capacity before training
CHECKPOINT_PATH="$OUTPUT_DIR/checkpoints"
TENSORBOARD_DIR="$OUTPUT_DIR/tensorboard/$SLURM_JOB_NAME-$SLURM_JOBID"
WANDB_DIR="$OUTPUT_DIR/wandb"

mkdir -p "$CHECKPOINT_PATH" 

# WEIGHTS & BIASES CONFIG
WANDB_PROJECT="IN5640"
WANDB_EXP_NAME="7b"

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
DATA_ROOT=/cluster/projects/nn12345k/teams/tnn/data/nob_nno_eng_bpe_96k_10b

# Example data mixture (per file):
DATA_PATH="\
0.003825745450 /cluster/projects/nn12345k/teams/tnn/data/nob_nno_eng_bpe_96k_10b/nob/10_1_text_document \
0.114145013899 /cluster/projects/nn12345k/teams/tnn/data/nob_nno_eng_bpe_96k_10b/nob/9_1_text_document \
0.103822442962 /cluster/projects/nn12345k/teams/tnn/data/nob_nno_eng_bpe_96k_10b/nob/8_1_text_document \
0.059850878255 /cluster/projects/nn12345k/teams/tnn/data/nob_nno_eng_bpe_96k_10b/nob/8_2_text_document \
0.100427216500 /cluster/projects/nn12345k/teams/tnn/data/nob_nno_eng_bpe_96k_10b/nob/7_1_text_document \
0.027274697615 /cluster/projects/nn12345k/teams/tnn/data/nob_nno_eng_bpe_96k_10b/nob/7_2_text_document \
0.073875609622 /cluster/projects/nn12345k/teams/tnn/data/nob_nno_eng_bpe_96k_10b/nob/6_1_text_document \
0.048352026798 /cluster/projects/nn12345k/teams/tnn/data/nob_nno_eng_bpe_96k_10b/nob/5_1_text_document \
0.000168803278 /cluster/projects/nn12345k/teams/tnn/data/nob_nno_eng_bpe_96k_10b/nno/10_1_text_document \
0.004081927734 /cluster/projects/nn12345k/teams/tnn/data/nob_nno_eng_bpe_96k_10b/nno/9_1_text_document \
0.005860832481 /cluster/projects/nn12345k/teams/tnn/data/nob_nno_eng_bpe_96k_10b/nno/8_1_text_document \
0.004482174508 /cluster/projects/nn12345k/teams/tnn/data/nob_nno_eng_bpe_96k_10b/nno/7_1_text_document \
0.002327891397 /cluster/projects/nn12345k/teams/tnn/data/nob_nno_eng_bpe_96k_10b/nno/6_1_text_document \
0.001504739502 /cluster/projects/nn12345k/teams/tnn/data/nob_nno_eng_bpe_96k_10b/nno/5_1_text_document \
0.004088559045 /cluster/projects/nn12345k/teams/tnn/data/nob_nno_eng_bpe_96k_10b/eng/10_1.ab_text_document \
0.071957916930 /cluster/projects/nn12345k/teams/tnn/data/nob_nno_eng_bpe_96k_10b/eng/10_1.cc_text_document \
0.030109478273 /cluster/projects/nn12345k/teams/tnn/data/nob_nno_eng_bpe_96k_10b/eng/10_1.ia_text_document \
0.072036339860 /cluster/projects/nn12345k/teams/tnn/data/nob_nno_eng_bpe_96k_10b/eng/10_2.cc_text_document \
0.072033940572 /cluster/projects/nn12345k/teams/tnn/data/nob_nno_eng_bpe_96k_10b/eng/10_3.cc_text_document \
0.071940730245 /cluster/projects/nn12345k/teams/tnn/data/nob_nno_eng_bpe_96k_10b/eng/10_4.cc_text_document \
0.072008400864 /cluster/projects/nn12345k/teams/tnn/data/nob_nno_eng_bpe_96k_10b/eng/10_5.cc_text_document \
0.055824634211 /cluster/projects/nn12345k/teams/tnn/data/nob_nno_eng_bpe_96k_10b/eng/10_6.cc_text_document"

DATA_CACHE_PATH=/cluster/work/projects/nn12345k/$USER/data_cache
TOKENIZER_MODEL=/cluster/projects/nn12345k/teams/tnn/tokenizers/nob_nno_eng_bpe_96k_10b


mkdir -p "$DATA_CACHE_PATH" "$WANDB_DIR" "$TENSORBOARD_DIR"

# MODEL
NUM_LAYERS=40
HIDDEN_SIZE=4096
FFN_HIDDEN_SIZE=10240
NUM_ATTENTION_HEADS=32
NUM_QUERY_GROUPS=8
TIE_WORD_EMBEDDINGS=1
INIT_METHOD_STD=0.02
SEQ_LENGTH=4096
ROTARY_BASE=100000
KV_CHANNELS=128

# PARALLELISM
PIPELINE_MODEL_PARALLEL_SIZE=1
TENSOR_MODEL_PARALLEL_SIZE=2
CONTEXT_PARALLEL_SIZE=1
NUM_LAYERS_PER_VIRTUAL_PIPELINE_STAGE=1
PROFILE=0

# OPTIMIZER
ADAM_BETA1=0.9
ADAM_BETA2=0.95
ADAM_EPS=1e-8

LR=0.001
MIN_LR=0
WARMUP_FRACTION=3/100

COOLDOWN_FRACTION=0
CLIP_GRAD=1.0
WEIGHT_DECAY=0.1    # match scaling law setup

# TRAINING
FSDP=0
GLOBAL_BATCH_SIZE=256
MICRO_BATCH_SIZE=4
RECOMPUTATION=0
TRAIN_TOKENS=55_507_932_713    # 60 iterations x 256 sequences x 4096 tokens

# SAVING AND EVALUATION
LOG_INTERVAL=1
SAVE_INTERVAL=382 # 400m tokens
EVAL_INTERVAL=477 # .5B tokens
EVAL_ITERS=10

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

# Check divisibility for 32 GPU default allocation (and overridden node counts).
WORLD_GPU_COUNT=$((SLURM_NNODES * SLURM_GPUS_ON_NODE))
MODEL_PARALLEL=$((TENSOR_MODEL_PARALLEL_SIZE * PIPELINE_MODEL_PARALLEL_SIZE * CONTEXT_PARALLEL_SIZE))
if (( WORLD_GPU_COUNT % MODEL_PARALLEL != 0 )); then echo "Invalid parallelism" >&2; exit 1; fi
DP_SIZE=$((WORLD_GPU_COUNT / MODEL_PARALLEL))
if (( GLOBAL_BATCH_SIZE % (DP_SIZE * MICRO_BATCH_SIZE) != 0 )); then
    echo "GBS must be divisible by DP * micro-batch (DP=$DP_SIZE)" >&2; exit 1
fi

# Fail before allocating training processes if the input mixture is not configured.
if [[ "$DATA_PATH" == REPLACE_WITH_WEIGHTED_96K_DATA_PATHS ]]; then
    echo "ERROR: Configure DATA_PATH with real 96k-tokenized .bin/.idx prefixes" >&2
    exit 1
fi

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
    --log-memory-to-tensorboard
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
    --save "$CHECKPOINT_PATH"
    --load "$CHECKPOINT_PATH"
    --save-interval "$SAVE_INTERVAL"
    --exit-duration-in-mins "$EXIT_DURATION_MINS"
)  # Benchmark: no checkpoint load or save

# Keep argument boundaries intact (especially --data-path, which contains spaces).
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
if [[ "${ENABLE_WANDB:-0}" == "1" ]]; then
    srun apptainer exec --nv -B "$BASE_DIR" -B "$BIND_DIRS" "$CONTAINER" wandb offline
fi
######################################################################
#
# Run the command through the launch script with srun.
# Note that any node-specific setup needs to go into the launch script.
#
######################################################################

echo '============= COMMAND: ============='
echo "$COMMAND"
echo '===================================='

echo "BENCHMARK TP=$TENSOR_MODEL_PARALLEL_SIZE MICRO=$MICRO_BATCH_SIZE GBS=$GLOBAL_BATCH_SIZE ITERS=$TRAIN_ITERS"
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
