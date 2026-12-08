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

class PretrainedUNet:
    def __init__(self, dropout=0.2, learning_rate=1e-3, **kwargs):
        inputs = layers.Input(shape=(None, None, 3))      # any size divisible by 32
        x = tf.keras.applications.resnet50.preprocess_input(inputs)   # expects 0-255 pixels

        # Encoder: ResNet50
        encoder = tf.keras.applications.ResNet50(include_top=False, weights="imagenet",
                                                 input_tensor=x)
        encoder.trainable = False
        self.encoder_layers = encoder.layers

        skips = [encoder.get_layer(name).output for name in [
            "conv1_relu",          # 1/2 size,  64 channels
            "conv2_block3_out",    # 1/4 size,  256 channels
            "conv3_block4_out",    # 1/8 size,  512 channels
            "conv4_block6_out",    # 1/16 size, 1024 channels
        ]]

        # Bottleneck (1/32 size)
        x = encoder.get_layer("conv5_block3_out").output
        if dropout > 0:
            x = layers.Dropout(dropout)(x)

        # Decoder
        for skip, filters in zip(reversed(skips), [256, 128, 64, 32]):
            x = layers.Conv2DTranspose(filters, 2, strides=2, padding="same")(x)
            x = layers.Concatenate()([x, skip])
            x = self._conv_block(x, filters)

        # Back to full resolution (conv1 is already at 1/2 size)
        x = layers.Conv2DTranspose(16, 2, strides=2, padding="same")(x)
        x = self._conv_block(x, 16)

        # Probability of Waldo at each pixel
        outputs = layers.Conv2D(1, 1, activation="sigmoid", dtype="float32")(x)

        self.model = models.Model(inputs, outputs, name="pretrained_unet")
        self._compile(learning_rate)

    def unfreeze_encoder(self, learning_rate):
        '''Fine-tune the encoder, but keep its BatchNorm layers frozen.'''
        for layer in self.encoder_layers:
            layer.trainable = not isinstance(layer, layers.BatchNormalization)
        self._compile(learning_rate)          # changes to trainable need a recompile

    def _compile(self, learning_rate):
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