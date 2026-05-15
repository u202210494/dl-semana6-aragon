import time
from pathlib import Path

import numpy as np
from tensorflow import keras

class EpochTimeCallback(keras.callbacks.Callback):
    def on_train_begin(self, logs=None):
        self.epoch_times = []

    def on_epoch_begin(self, epoch, logs=None):
        self._start_time = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        self.epoch_times.append(time.perf_counter() - self._start_time)

def compile_model(model, learning_rate=1e-3):
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy'],
    )
    return model

def train_model(model, train_ds, val_ds, epochs=10, learning_rate=1e-3, output_dir='../results', model_name='model'):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = compile_model(model, learning_rate=learning_rate)
    epoch_time_callback = EpochTimeCallback()

    callbacks = [
        epoch_time_callback,
        keras.callbacks.ModelCheckpoint(output_dir / f'{model_name}.keras', monitor='val_accuracy', save_best_only=True, verbose=0),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=2,
    )

    np.save(output_dir / f'{model_name}_epoch_times.npy', np.array(epoch_time_callback.epoch_times, dtype=float))
    best_model = keras.models.load_model(output_dir / f'{model_name}.keras')
    best_model.save(output_dir / f'{model_name}_final.keras')
    return history, epoch_time_callback.epoch_times, best_model

def evaluate_model(model, test_ds):
    loss, accuracy = model.evaluate(test_ds, verbose=0)
    return {'test_loss': float(loss), 'test_accuracy': float(accuracy)}
