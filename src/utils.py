import pickle
import numpy as np
from src.config import LABEL_PATH, TRAITS

def load_labels():
    with open(LABEL_PATH, "rb") as f:
        raw_labels = pickle.load(f, encoding='latin1')
    labels_dict = {}
    for k in raw_labels['extraversion'].keys():
        name = k.split('.')[0]
        labels_dict[name] = {t: float(raw_labels[t][k]) for t in TRAITS}
    return labels_dict

def r2_score(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    ss_res = np.sum((y_true - y_pred)**2, axis=0)
    ss_tot = np.sum((y_true - np.mean(y_true, axis=0))**2, axis=0)
    return 1 - ss_res/(ss_tot+1e-8)
