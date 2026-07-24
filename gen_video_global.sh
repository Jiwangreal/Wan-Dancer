# 激活虚拟环境
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/venv_wan_dancer/bin/activate"

# 加载 DTK 环境(海光 DCU 必需)
# 优先使用 module 系统(标准方式)
if command -v module &>/dev/null; then
    module purge
    module load compiler/dtk/26.04
fi
# 兼容旧式 env.sh
if [ -f /opt/hygon/env.sh ]; then
    source /opt/hygon/env.sh
fi

# 添加本地 lib 目录(解决 libmsgpackc.so.2 问题)
export LD_LIBRARY_PATH=$(dirname "$0")/local_lib:$LD_LIBRARY_PATH

# 用法: bash gen_video_global.sh <image_path> <prompt_path> <music_path>
# 示例: bash gen_video_global.sh gen_video/ref_image/5001.jpg gen_video/prompt/踢踏舞_local.txt gen_video/music/TapDance.wav
if [ $# -ne 3 ]; then
    echo "用法: $0 <image_path> <prompt_path> <music_path>"
    echo "示例: $0 gen_video/ref_image/5001.jpg gen_video/prompt/踢踏舞_local.txt gen_video/music/TapDance.wav"
    exit 1
fi

seed=0
image_path="$1"
prompt_path="$2"
music_path="$3"
output_folder="outputs/global_video/"
timestamp=$(date "+%Y%m%d_%H%M%S_%N")
num_inference_steps=48
cfg_scale=5

main_process_ip=${MASTER_ADDR:-localhost}
main_process_port=${MASTER_PORT:-8899}
machine_rank=${RANK:-0}
num_machines=${WORLD_SIZE:-1}
gpu_count=2
num_processes=$((num_machines * gpu_count))

torchrun \
    --nproc_per_node=${gpu_count} \
    --master_addr=${main_process_ip} \
    --master_port=${main_process_port} \
    --nnodes=${num_machines} \
    --node_rank=${machine_rank} \
    gen_video/gen_video_global.py \
    --seed $seed \
    --image_path $image_path \
    --prompt_path $prompt_path \
    --music_path $music_path \
    --output_folder $output_folder \
    --timestamp ${timestamp} \
    --num_inference_steps $num_inference_steps \
    --cfg_scale $cfg_scale