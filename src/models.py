from tensorflow import keras
from tensorflow.keras import layers


def _conv_block(x, filters, batch_norm=False, kernel_size=3, padding='same'):
    x = layers.Conv2D(filters, kernel_size, padding=padding, use_bias=not batch_norm)(x)
    if batch_norm:
        x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    return x

def build_lenet(input_shape=(64, 64, 3), num_classes=4, batch_norm=False):
    inputs = keras.Input(shape=input_shape)
    x = _conv_block(inputs, 6, batch_norm=batch_norm, kernel_size=5, padding='valid')
    x = layers.MaxPooling2D(pool_size=2)(x)

    x = _conv_block(x, 16, batch_norm=batch_norm, kernel_size=5, padding='valid')
    x = layers.MaxPooling2D(pool_size=2)(x)

    x = layers.Flatten()(x)
    x = layers.Dense(120, activation='relu')(x)
    x = layers.Dense(84, activation='relu')(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    return keras.Model(inputs, outputs, name='lenet_bn' if batch_norm else 'lenet')

def build_vgg11_lite(input_shape=(64, 64, 3), num_classes=4, batch_norm=False):
    inputs = keras.Input(shape=input_shape)
    x = _conv_block(inputs, 32, batch_norm=batch_norm)
    x = layers.MaxPooling2D(pool_size=2)(x)

    x = _conv_block(x, 64, batch_norm=batch_norm)
    x = layers.MaxPooling2D(pool_size=2)(x)

    x = _conv_block(x, 128, batch_norm=batch_norm)
    x = _conv_block(x, 128, batch_norm=batch_norm)
    x = layers.MaxPooling2D(pool_size=2)(x)

    x = _conv_block(x, 256, batch_norm=batch_norm)
    x = _conv_block(x, 256, batch_norm=batch_norm)
    x = layers.MaxPooling2D(pool_size=2)(x)

    x = _conv_block(x, 256, batch_norm=batch_norm)
    x = _conv_block(x, 256, batch_norm=batch_norm)
    x = layers.MaxPooling2D(pool_size=2)(x)

    x = layers.Flatten()(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    return keras.Model(inputs, outputs, name='vgg11_bn' if batch_norm else 'vgg11')
