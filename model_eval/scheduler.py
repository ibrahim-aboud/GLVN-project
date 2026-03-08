"""
CUDA_VISIBLE_DEVICES=3 python ./simple_arch.py \
  --cptpth ./../model_train/checkpoints1/checkpoint_0.04.pth \
  --datpth ./../data_gen/data/ \
  --tstpth ./../data_gen/data/test.txt \
  --outpth ./eval_results
"""

import os
import sys
from pathlib import Path


# Add the parent directory to sys.path to import the config file properly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import script


#alpha/beta/tokenizer
data_dir_path = "./../data_gen/"+script.TRAIN_DATASET_NAME+"/"
#on every architecture
checkpoint_path = f"./../model_train/checkpoints{script.SEED}/"
#on every architecture
evaluation_script_path = "./simple_arch.py"

nb_checkpoints = script.NB_CHECKPOINTS


checkpoints = []

if script.EVAL_ALL_CHECKPOINTS:
    for i in range(1,nb_checkpoints+1):
        epoch = i/nb_checkpoints
        checkpoints.append("checkpoint_"+f"{epoch:.2f}"+".pth")

checkpoints.append("best-model.pth")

#alpha/beta/tokenizer
test_datasets_pths = ["./../data_gen/"+name+"/test.txt" for name in script.EVAL_DATASETS_NAMES]
test_datasets_titles = script.EVAL_DATASETS_TITLES
test_datasets = list(zip(test_datasets_pths, test_datasets_titles))
#alpha/beta/tokenizer
output_path = "./eval_results"
use_busy_gpus = False
#best-model.pth
#joined_path = os.path.join(some_path, a_string)

import subprocess

def gpu_free(gpu_id, threshold=1000):  # MB
    out = subprocess.getoutput(f"nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i {gpu_id}")
    return (int(out.strip()) < threshold) or use_busy_gpus

jobs = [(checkpoint, dataset_pth, dataset_title) for checkpoint in checkpoints for dataset_pth, dataset_title in test_datasets]
gpus = script.DEVICE_EVAL_IDS

import time
import datetime
while jobs:
    for gpu in gpus:
        if not jobs:
            break
        if gpu_free(gpu):
            print(f"gpu number {gpu} is free, i'll use it")
            ckpt, test_pth, test_title = jobs.pop(0)
            print(f"evaluating {ckpt} on {test_title}")
            checkpoint_name = f"eval_{ckpt}_{test_title}"
            sub_path = ckpt
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            subprocess.Popen(f"screen -dmS eval_{ckpt}_{test_title}_{timestamp} bash -c 'CUDA_VISIBLE_DEVICES={gpu} python \"{evaluation_script_path}\" --cptpth \"{os.path.join(checkpoint_path, sub_path)}\" --datpth \"{data_dir_path}\" --tstpth \"{test_pth}\" --outpth \"{os.path.join(output_path, checkpoint_name)}\"; exit'", shell=True)
    time.sleep(30)  # poll every 30s
