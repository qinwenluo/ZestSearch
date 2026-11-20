# 挂载 ofs
sudo bash /mnt/common/jianshu/ofs/release/current/script/ofs_mount.sh ofs-llm-data /nfs/ofs-llm-ssd b00b083f426245d1a6abbc2f0164124a nmgmlmodeltrain
sudo bash /mnt/common/jianshu/ofs/release/current/script/ofs_mount.sh ofs-llab-volume /nfs/ofs-llab-hdd b1e837d84f284c3392c4e16065fad32e nmgllab

export BASE_MODEL='/nfs/ofs-llm-ssd/models/Qwen/Qwen2.5-3B-Instruct'

# 安装 flash_attn
pip install /nfs/volume-1593-3/user/luoqinwen/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl


export NNODES=1
export NODE_RANK=0
export MASTER_ADDR=127.0.0.1
export MODEL_PATH=$BASE_MODEL
bash tools/judge/start_server_multinode.sh

sleep 240

python tools/judge/test_judge.py