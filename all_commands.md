# 数据采集
cd /home/mingda/GBU_work/place_project
conda activate touchsensor
python -m placement_future_dp_mlp.capture_lerobot

# 数据预处理
conda activate lerobot_rm65
python -m placement_future_dp_mlp.train --source-format lerobot --prepare-only