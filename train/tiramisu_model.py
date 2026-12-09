import tensorflow as tf
from keras import layers, models

class Tiramisu:
    '''FC-DenseNet103 ("100 Layers Tiramisu", Jégou et al. 2017).'''

    def __init__(self, dropout=0.2, learning_rate=1e-3, growth_rate=16,
                 down_layers=(4, 5, 7, 10, 12), bottleneck_layers=15, **kwargs):
        self.growth_rate, self.dropout = growth_rate, dropout

        inputs = layers.Input(shape=(None, None, 3))      # any size divisible by 32
        x = layers.Rescaling(1.0 / 255)(inputs)
        x = layers.Conv2D(48, 3, padding="same")(x)

        # Down path: dense block, save skip, transition down
        skips = []
        for n in down_layers:
            x, _ = self._dense_block(x, n)
            skips.append(x)
            x = self._transition_down(x)

        # Bottleneck: pass on only the new feature maps
        _, x = self._dense_block(x, bottleneck_layers)

        # Up path: transition up, join skip, dense block
        for n, skip in zip(reversed(down_layers), reversed(skips)):
            x = layers.Conv2DTranspose(x.shape[-1], 3, strides=2, padding="same")(x)
            x = layers.Concatenate()([x, skip])
            full, x = self._dense_block(x, n)

        # Last block keeps all its feature maps
        outputs = layers.Conv2D(1, 1, activation="sigmoid", dtype="float32")(full)

        self.model = models.Model(inputs, outputs, name="tiramisu")
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate),
            loss=tf.keras.losses.BinaryFocalCrossentropy(gamma=2.0),
            metrics=[tf.keras.metrics.Recall(name="recall"),
                     tf.keras.metrics.Precision(name="precision")],
        )

    def _dense_block(self, x, n_layers):
        '''Each layer sees all earlier outputs. Returns (input + new maps, new maps only).'''
        new = []
        for _ in range(n_layers):
            y = layers.BatchNormalization()(x)
            y = layers.Activation("relu")(y)
            y = layers.Conv2D(self.growth_rate, 3, padding="same")(y)
            if self.dropout > 0:
                y = layers.Dropout(self.dropout)(y)
            new.append(y)
            x = layers.Concatenate()([x, y])
        return x, layers.Concatenate()(new) if len(new) > 1 else new[0]

    def _transition_down(self, x):
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.Conv2D(x.shape[-1], 1, padding="same")(x)
        if self.dropout > 0:
            x = layers.Dropout(self.dropout)(x)
        return layers.MaxPooling2D(2)(x)