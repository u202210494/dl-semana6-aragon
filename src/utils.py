from pathlib import Path

import pandas as pd
import tensorflow as tf
from tensorflow import keras

def resolve_data_dir(project_root=None):
    root = Path(project_root) if project_root else Path(__file__).resolve().parents[1]
    if (root / 'TRAIN').exists() and (root / 'TEST').exists():
        return root

    candidates = [root / 'data' / 'images', root / 'data']
    for candidate in candidates:
        train_dir = candidate / 'TRAIN'
        test_dir = candidate / 'TEST'
        if train_dir.exists() and test_dir.exists():
            return candidate
    raise FileNotFoundError('Could not find TRAIN and TEST folders under data/')

def make_datasets(data_dir=None, image_size=(64, 64), batch_size=32, validation_split=0.1, seed=42):
    data_dir = resolve_data_dir(data_dir) if data_dir is not None else resolve_data_dir()
    train_dir = Path(data_dir) / 'TRAIN'
    test_dir = Path(data_dir) / 'TEST'

    train_ds = keras.utils.image_dataset_from_directory(
        train_dir,
        labels='inferred',
        label_mode='int',
        image_size=image_size,
        batch_size=batch_size,
        validation_split=validation_split,
        subset='training',
        seed=seed,
        shuffle=True,
    )
    class_names = train_ds.class_names

    val_ds = keras.utils.image_dataset_from_directory(
        train_dir,
        labels='inferred',
        label_mode='int',
        image_size=image_size,
        batch_size=batch_size,
        validation_split=validation_split,
        subset='validation',
        seed=seed,
        shuffle=True,
    )

    test_ds = keras.utils.image_dataset_from_directory(
        test_dir,
        labels='inferred',
        label_mode='int',
        image_size=image_size,
        batch_size=batch_size,
        shuffle=False,
    )

    rescaling = keras.layers.Rescaling(1.0 / 255.0)

    train_ds = train_ds.map(lambda x, y: (rescaling(x), y))
    val_ds = val_ds.map(lambda x, y: (rescaling(x), y))
    test_ds = test_ds.map(lambda x, y: (rescaling(x), y))

    return train_ds, val_ds, test_ds, class_names

def count_params(model):
    return int(model.count_params())

def history_to_frame(history, model_name, epoch_times=None):
    epochs = len(history.history['loss'])
    frame = pd.DataFrame({
        'epoch': list(range(1, epochs + 1)),
        'model': model_name,
        'train_loss': history.history['loss'],
        'train_accuracy': history.history['accuracy'],
        'val_loss': history.history['val_loss'],
        'val_accuracy': history.history['val_accuracy'],
    })
    if epoch_times is not None:
        frame['epoch_time'] = epoch_times
    return frame
