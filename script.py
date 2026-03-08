import subprocess
import sys
import os


#___________________________HYPERPRAMETERS_____________________________

# data generation :
MAX_DIGIT_COUNT = 3
MAX_CHAR_COUNT = 10
MIN_CHAR_COUNT = 5
MAX_NESTING_DEPTH = 2
MIN_LINE_COUNT = 5
MAX_LINE_COUNT = 10 
OUTPUT_DATASET_NAME = "train_data" # do not use 'data' as a name, nor any name of an exisiting dataset within data_gen folder

DATA_SIZE = 1_000_000
NB_PROCESSES = 10




# training :

DEVICE_IDS = [0,1,2,3]
NB_CHECKPOINTS = 10
TRAIN_DATASET_NAME = 'train_data'
SEED = 1



# evaluation :

EVAL_DATASETS_NAMES = ['train_data', 'ood_data']
EVAL_DATASETS_TITLES = ['in_distribution', 'out_of_distribution']
# the previous two lists must be of the same length

EVAL_ALL_CHECKPOINTS = False



DEVICE_EVAL_IDS = [0,1,2,3]


# General
generate_data = False
train_model = True
evaluate_model = False





def run_in_screen(session_name, command_list, working_dir):
    print(f"--- Starting {session_name} in directory: {working_dir} ---")
    print(f"Executing: {' '.join(command_list)}")
    
    # Prepend the screen command instructions
    screen_cmd = ["screen", "-D", "-m", "-S", session_name] + command_list
    
    try:
        # cwd=working_dir forces the script to run as if you cd'd into that folder first
        subprocess.run(screen_cmd, cwd=working_dir, check=True)
        print(f"--- {session_name} completed successfully. ---\n")
    except subprocess.CalledProcessError as e:
        print(f"--- ERROR: {session_name} failed with exit code {e.returncode}. ---")
        return False
    return True

if __name__ == "__main__":
    # Define the sequence of scripts and their exact commands
    base_dir = os.path.abspath(os.path.dirname(__file__))
    tasks = []


    if generate_data:
        tasks.extend([
        {
            "session": "Step1_DataGen",
            "cwd": os.path.join(base_dir, "data_gen"),
            "cmd": ["python3", "tinypy_code_tracing_generator_parallel.py", "--num-processes", str(NB_PROCESSES), "--num-snippets", str(DATA_SIZE)]
        },
        {
            "session": "Step2_Filter",
            "cwd": os.path.join(base_dir, "data_gen"),
            "cmd": ["python3", "determinism_filtering_parallel.py"]
        },
        {
            "session": "Step3_Prep",
            "cwd": os.path.join(base_dir, "data_gen"),
            "cmd": ["python3", "data_preparation_CB_parallel.py"]
        },
        {
            "session": "Step3.5_Rename",
            "cwd": os.path.join(base_dir, "data_gen"),
            "cmd": ["mv", "data", OUTPUT_DATASET_NAME]
        }
        ])
    if train_model : 
        tasks.extend([
        {
            "session": "Step4_Train",
            "cwd": os.path.join(base_dir, "model_train"),
            "cmd": ["torchrun", "--standalone", "--nproc-per-node="+str(len(DEVICE_IDS)), "optimus_train_new.py"]
        }
        ])

    if evaluate_model : 
        tasks.extend([
        {
            "session": "Step5_Eval",
            "cwd": os.path.join(base_dir, "model_eval"),
            "cmd": ["python3", "scheduler.py"]
        }
        ])

    # Execute them in order
    for task in tasks:
        success = run_in_screen(task["session"], task["cmd"], task["cwd"])
        if not success:
            print("Pipeline halted due to an error in the sequence.")
            sys.exit(1) # Stop the script if any step fails
            
    print("All tasks in the sequence have finished successfully!")