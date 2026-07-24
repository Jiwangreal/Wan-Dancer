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

# 用法: bash gen_video_local.sh <image_path> <prompt_path> <music_path> [global_video_path]
# 示例: bash gen_video_local.sh gen_video/ref_image/5001.jpg gen_video/prompt/踢踏舞_local.txt gen_video/music/TapDance.wav
#       bash gen_video_local.sh gen_video/ref_image/5001.jpg gen_video/prompt/踢踏舞_local.txt gen_video/music/TapDance.wav outputs/global_video/xxx.mp4
if [ $# -lt 3 ]; then
    echo "用法: $0 <image_path> <prompt_path> <music_path> [global_video_path]"
    echo "示例: $0 gen_video/ref_image/5001.jpg gen_video/prompt/踢踏舞_local.txt gen_video/music/TapDance.wav"
    echo "      如果不传 global_video_path，会自动查找最新生成的 global 视频"
    exit 1
fi

seed=0
image_path="$1"
prompt_path="$2"
music_path="$3"
output_folder="outputs/final_video/"
timestamp=$(date "+%Y%m%d_%H%M%S_%N")
num_inference_steps=24
cfg_scale=5

# 自动推导 global_video_path（如果未提供）
if [ -n "$4" ]; then
    global_video_path="$4"
else
    # 从 image_path 和 music_path 推导文件名模式
    image_name=$(basename "$image_path" | sed 's/\.[^.]*$//')
    music_name=$(basename "$music_path" | sed 's/\.[^.]*$//')
    pattern="outputs/global_video/${image_name}_${music_name}_seed${seed}_*.mp4"
    # 找最新的匹配文件
    global_video_path=$(ls -t $pattern 2>/dev/null | head -1)
    if [ -z "$global_video_path" ]; then
        echo "错误: 找不到匹配的 global 视频 ($pattern)"
        echo "请手动指定: $0 $1 $2 $3 outputs/global_video/<实际文件名>.mp4"
        exit 1
    fi
    echo "自动检测到 global 视频: $global_video_path"
fi

main_process_ip=${MASTER_ADDR:-localhost}
main_process_port=${MASTER_PORT:-8089}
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
    gen_video/gen_video_local.py \
    --seed $seed \
    --image_path $image_path \
    --prompt_path $prompt_path \
    --music_path $music_path \
    --output_folder $output_folder \
    --timestamp ${timestamp} \
    --num_inference_steps $num_inference_steps \
    --cfg_scale $cfg_scale \
    --global_video_path $global_video_path