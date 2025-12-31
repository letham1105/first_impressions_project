# preprocess_half_dataset.py
import numpy as np
import cv2
import librosa
import ffmpeg
import pickle
from pathlib import Path
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import pandas as pd


# -----------------------------
# Config
# -----------------------------
audio_duration_sec = 16       # giây
audio_sr = 16000
n_frames_sampled = 15
frame_size = (224, 224)
n_mfcc = 40
max_mfcc_frames = 300
traits = ['extraversion','agreeableness','conscientiousness','neuroticism','openness']

DATA_DIR = Path(__file__).parent / "data"
TRAIN_OUT = Path(__file__).parent / "processed/train"
VAL_OUT   = Path(__file__).parent / "processed/val"
TRAIN_OUT.mkdir(parents=True, exist_ok=True)
VAL_OUT.mkdir(parents=True, exist_ok=True)

# -----------------------------
# Load label
# -----------------------------
LABEL_PATH = DATA_DIR / "train-annotation" / "annotation_training.pkl"
with open(LABEL_PATH, "rb") as f:
    raw_labels = pickle.load(f, encoding='latin1')

labels_dict = {}
for k in raw_labels['extraversion'].keys():
    name = Path(k).stem
    labels_dict[name] = {t: float(raw_labels[t][k]) for t in traits}

# -----------------------------
# Danh sách video (chỉ 1 nửa dataset)
# -----------------------------
train_folders = [DATA_DIR / f"train-{i}" for i in range(1, 4)]  # train-1 → train-3
all_videos = []
for folder in train_folders:
    if folder.exists():
        for sub in folder.glob("training80*"):
            if sub.is_dir():
                all_videos.extend(sub.glob("*.mp4"))

# Chỉ giữ video có label
all_videos = [v for v in all_videos if v.stem in labels_dict]

# Train/val split
train_files, val_files = train_test_split(all_videos, test_size=0.15, random_state=42, shuffle=True)

# -----------------------------
# Hàm extract audio → MFCC
# -----------------------------
def extract_audio(p, duration=audio_duration_sec):
    try:
        out, _ = (
            ffmpeg.input(str(p))
            .output("-", format="s16le", acodec="pcm_s16le", ac=1, ar=audio_sr)
            .global_args('-loglevel', 'error')
            .run(capture_stdout=True, capture_stderr=True)
        )
        audio = np.frombuffer(out, np.int16).astype(np.float32)/32768.0
        max_len = duration*audio_sr
        if len(audio) < max_len:
            audio = np.pad(audio, (0,max_len-len(audio)))
        else:
            audio = audio[:max_len]
        return audio
    except:
        return np.zeros(duration*audio_sr, dtype=np.float32)

def get_mfcc(audio):
    mfcc = librosa.feature.mfcc(y=audio, sr=audio_sr, n_mfcc=n_mfcc)
    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)
    x = np.concatenate([mfcc, delta, delta2], axis=0)
    x = (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True)+1e-8)
    if x.shape[1]<max_mfcc_frames:
        x = np.pad(x, ((0,0),(0,max_mfcc_frames-x.shape[1])), mode='constant')
    else:
        x = x[:,:max_mfcc_frames]
    return x.reshape(-1, max_mfcc_frames,1).astype(np.float32)

# -----------------------------
# Hàm lấy frame video
# -----------------------------
def get_frames(video_path):
    try:
        cap = cv2.VideoCapture(str(video_path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0: return np.zeros((n_frames_sampled,*frame_size,3), dtype=np.float32)
        indices = np.linspace(0,total-1,n_frames_sampled, dtype=int)
        frames = []
        for i in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES,i)
            ret, f = cap.read()
            if ret:
                f = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
                f = cv2.resize(f, frame_size)
                frames.append(f)
            else:
                frames.append(np.zeros((*frame_size,3),dtype=np.uint8))
        cap.release()
        frames = np.array(frames,dtype=np.float32)/255.0
        return frames
    except:
        return np.zeros((n_frames_sampled,*frame_size,3),dtype=np.float32)

# -----------------------------
# Xử lý 1 video
# -----------------------------
def process_video(video_path, save_dir):
    try:
        name = video_path.stem
        save_path = save_dir / f"{name}.npz"
        if save_path.exists():
            return True
        audio = extract_audio(video_path)
        mfcc = get_mfcc(audio)
        frames = get_frames(video_path)
        label = np.array([labels_dict[name][t] for t in traits], dtype=np.float32)
        np.savez_compressed(save_path, mfcc=mfcc, frames=frames, label=label)
        return True
    except Exception as e:
        print(f"❌ Failed {video_path.name}: {e}")
        return False

# -----------------------------
# Xử lý cả dataset
# -----------------------------
def process_dataset(files, save_dir):
    count = 0
    for v in tqdm(files, ncols=100, desc=str(save_dir.name)):
        if process_video(v, save_dir):
            count +=1
    return count

# -----------------------------
# Hàm in bảng tổng quan
# -----------------------------
def print_dataset_summary(folder, split_name):
    npz_files = list(folder.glob("*.npz"))
    meta_list = []
    for f in npz_files:
        npz = np.load(f)
        meta_list.append({
            "name": f.stem,
            "mfcc_shape": npz['mfcc'].shape,
            "frames_shape": npz['frames'].shape,
            **{traits[i]: float(npz['label'][i]) for i in range(len(traits))}
        })
    df = pd.DataFrame(meta_list)
    print(f"\n=== {split_name} Dataset Summary ===")
    print(df.head(10))
    print(f"Total {split_name} samples: {len(df)}")

# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":
    train_count = process_dataset(train_files, TRAIN_OUT)
    val_count = process_dataset(val_files, VAL_OUT)
    print(f"\nProcessed {train_count} training videos")
    print(f"Processed {val_count} validation videos")

    # In bảng trực tiếp
    print_dataset_summary(TRAIN_OUT, "Train")
    print_dataset_summary(VAL_OUT, "Validation")