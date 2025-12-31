from pathlib import Path

INPUT_PATH = Path(__file__).parent / "data"  # trỏ tới src/data
TRAIN_OUT = Path(__file__).parent / "processed/train"
VAL_OUT   = Path(__file__).parent / "processed/val"

# Các thông số khác
N_FRAMES = 15
FRAME_SIZE = (224,224)
N_MFCC = 40
MAX_MFCC_FRAMES = 300
EPOCHS = 50 


TRAITS = ['extraversion','agreeableness','conscientiousness','neuroticism','openness']

# Nếu cần trỏ tới dataset folder
DATASET_FOLDER = next((p for p in INPUT_PATH.iterdir() if "train" in p.name.lower()), None)
LABEL_PATH = INPUT_PATH / "train-annotation" / "annotation_training.pkl"
