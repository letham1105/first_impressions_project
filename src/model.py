from tensorflow.keras import layers, models, applications
import tensorflow as tf
from src.config import N_FRAMES, FRAME_SIZE, N_MFCC, MAX_MFCC_FRAMES, TRAITS

def concordance_ccc(y_true, y_pred):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    mean_true = tf.reduce_mean(y_true, axis=0)
    mean_pred = tf.reduce_mean(y_pred, axis=0)
    var_true = tf.reduce_mean((y_true - mean_true)**2, axis=0)
    var_pred = tf.reduce_mean((y_pred - mean_pred)**2, axis=0)
    cov = tf.reduce_mean((y_true - mean_true)*(y_pred - mean_pred), axis=0)
    ccc = (2.0 * cov) / (var_true + var_pred + tf.square(mean_true - mean_pred) + 1e-8)
    return tf.reduce_mean(ccc)

def build_model():
    # Audio branch
    audio_input = layers.Input(shape=(N_MFCC*3, MAX_MFCC_FRAMES, 1), name='audio_input')
    x = layers.Conv2D(32,(3,3),activation='relu',padding='same')(audio_input)
    x = layers.Conv2D(64,(3,3),activation='relu',padding='same')(x)
    x = layers.GlobalAveragePooling2D()(x)
    audio_out = layers.Dense(64, activation='relu')(x)

    # Video branch
    frames_input = layers.Input(shape=(N_FRAMES, FRAME_SIZE[0], FRAME_SIZE[1],3), name='frames_input')
    base_cnn = applications.MobileNetV2(weights='imagenet', include_top=False, input_shape=(FRAME_SIZE[0], FRAME_SIZE[1],3))
    base_cnn.trainable = False
    y = layers.TimeDistributed(base_cnn)(frames_input)
    y = layers.TimeDistributed(layers.GlobalAveragePooling2D())(y)
    y = layers.LSTM(64)(y)

    # Fusion
    z = layers.Concatenate()([audio_out, y])
    z = layers.Dense(128, activation='relu')(z)
    z = layers.Dense(len(TRAITS), activation='linear')(z)

    model = models.Model(inputs=[audio_input, frames_input], outputs=z)
    return model
