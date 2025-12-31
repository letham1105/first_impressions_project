# dataset_tf.py
import tensorflow as tf
import numpy as np
from pathlib import Path
from src.config import TRAIN_OUT, VAL_OUT

N_FRAMES = 15
FRAME_SIZE = (224,224)
N_MFCC = 40
MAX_MFCC_FRAMES = 300
TRAITS = ['extraversion','agreeableness','conscientiousness','neuroticism','openness']

def load_npz(path):
    data = np.load(path.numpy(), allow_pickle=True)
    return data['mfcc'].astype(np.float32), data['frames'].astype(np.float32), data['label'].astype(np.float32)

def tf_load_npz(path):
    mfcc, frames, label = tf.py_function(load_npz, [path], [tf.float32, tf.float32, tf.float32])
    mfcc.set_shape([N_MFCC*3, MAX_MFCC_FRAMES, 1])
    frames.set_shape([N_FRAMES, FRAME_SIZE[0], FRAME_SIZE[1], 3])
    label.set_shape([len(TRAITS)])
    return (mfcc, frames), label

def make_dataset(folder, batch=8):
    files = list(folder.glob("*.npz"))
    ds = tf.data.Dataset.from_tensor_slices([str(f) for f in files])
    ds = ds.map(tf_load_npz, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch).prefetch(tf.data.AUTOTUNE)
    return ds

train_ds = make_dataset(TRAIN_OUT)
val_ds   = make_dataset(VAL_OUT)
