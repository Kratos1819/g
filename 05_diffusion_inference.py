# pip install tensorflow numpy
import tensorflow as tf
import numpy as np

# Simple denoiser model (small conv autoencoder)
def get_denoiser(input_shape=(28,28,1)):
    inputs = tf.keras.Input(shape=input_shape)
    x = tf.keras.layers.Conv2D(32, 3, activation='relu', padding='same')(inputs)
    x = tf.keras.layers.MaxPool2D()(x)
    x = tf.keras.layers.Conv2D(64, 3, activation='relu', padding='same')(x)
    x = tf.keras.layers.UpSampling2D()(x)
    x = tf.keras.layers.Conv2D(32, 3, activation='relu', padding='same')(x)
    x = tf.keras.layers.Conv2D(1, 3, activation='sigmoid', padding='same')(x)
    return tf.keras.Model(inputs, x)

# Simple inference demo: add noise to an MNIST sample and denoise
def demo_inference():
    (x_train, _), _ = tf.keras.datasets.mnist.load_data()
    x = x_train[:16].astype('float32') / 255.0
    x = np.expand_dims(x, -1)

    denoiser = get_denoiser()
    # For demo purposes, we'll train for a very small number of steps so inference runs
    denoiser.compile(optimizer='adam', loss='mse')

    # Create noisy targets and train briefly (illustrative only)
    noisy = x + np.random.normal(0, 0.5, size=x.shape)
    noisy = np.clip(noisy, 0.0, 1.0)

    denoiser.fit(noisy, x, epochs=1, batch_size=8)

    # Inference: denoise a random noisy image
    sample = noisy[0:1]
    denoised = denoiser.predict(sample)
    print('Noisy sample min/max:', sample.min(), sample.max())
    print('Denoised sample min/max:', denoised.min(), denoised.max())

if __name__ == '__main__':
    demo_inference()
