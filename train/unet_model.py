import tensorflow as tf
from keras import layers, models

class UNet:
    def __init__(self, base_filters=32, depth=4, dropout=0.0, learning_rate=1e-3, **kwargs):
        inputs = layers.Input(shape=(None, None, 3))      # any size divisible by 2**depth
        x = layers.Rescaling(1.0 / 255)(inputs)

        # Encoder
        skips = []
        for i in range(depth):
            x = self._conv_block(x, base_filters * 2**i)
            skips.append(x)
            x = layers.MaxPooling2D(2)(x)

        # Bottleneck
        x = self._conv_block(x, base_filters * 2**depth)
        if dropout > 0:
            x = layers.Dropout(dropout)(x)

        # Decoder
        for i in reversed(range(depth)):
            x = layers.Conv2DTranspose(base_filters * 2**i, 2, strides=2, padding="same")(x)
            x = layers.Concatenate()([x, skips[i]])
            x = self._conv_block(x, base_filters * 2**i)

        # Probability of Waldo at each pixel
        outputs = layers.Conv2D(1, 1, activation="sigmoid")(x)

        self.model = models.Model(inputs, outputs, name="unet")
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate),
            loss=tf.keras.losses.BinaryFocalCrossentropy(gamma=2.0),
            metrics=[tf.keras.metrics.Recall(name="recall"),
                     tf.keras.metrics.Precision(name="precision")],
        )

    @staticmethod
    def _conv_block(x, filters):
        for _ in range(2):
            x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization()(x)
            x = layers.Activation("relu")(x)
        return x