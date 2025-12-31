import tensorflow as tf
import numpy as np
from src.dataset import val_ds
from src.utils import r2_score
import matplotlib.pyplot as plt
from src.config import N_FRAMES

class CCCValidationCallback(tf.keras.callbacks.Callback):
    def __init__(self, val_ds):
        super().__init__()
        self.val_ds = val_ds

    def on_epoch_end(self, epoch, logs=None):
        all_gt = []
        all_pred = []
        for (mfcc, frames), labels in self.val_ds:
            pred = self.model.predict([mfcc, frames], verbose=0)
            all_gt.append(labels.numpy())
            all_pred.append(pred)
        all_gt = np.concatenate(all_gt, axis=0)
        all_pred = np.concatenate(all_pred, axis=0)
        mean_ccc = []
        for i in range(all_gt.shape[1]):
            gt_i = all_gt[:,i]
            pred_i = all_pred[:,i]
            mean_true = np.mean(gt_i)
            mean_pred = np.mean(pred_i)
            var_true = np.mean((gt_i - mean_true)**2)
            var_pred = np.mean((pred_i - mean_pred)**2)
            cov = np.mean((gt_i - mean_true)*(pred_i - mean_pred))
            mean_ccc.append((2 * cov) / (var_true + var_pred + (mean_true - mean_pred)**2 + 1e-8))
        logs['val_ccc'] = np.mean(mean_ccc)
        print(f"\nEpoch {epoch+1}: Validation CCC per trait: {np.round(mean_ccc,4)}, mean CCC: {logs['val_ccc']:.4f}")

class SampleMetricCallback(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        (mfcc, frames), label = next(iter(val_ds))
        mfcc_np = mfcc.numpy() if isinstance(mfcc, tf.Tensor) else mfcc
        frames_np = frames.numpy() if isinstance(frames, tf.Tensor) else frames
        label_np = label.numpy() if isinstance(label, tf.Tensor) else label
        pred = self.model.predict([mfcc_np, frames_np], verbose=0)
        print(f"\n=== Epoch {epoch+1} sample GT vs Pred ===")
        for i in range(min(3, len(label_np))):
            print("GT:   ", label_np[i])
            print("Pred: ", pred[i])
        mae = np.mean(np.abs(label_np - pred), axis=0)
        r2 = r2_score(label_np, pred)
        print("\nMAE per trait:", mae)
        print("R² per trait:", r2)
