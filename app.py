import os
import tensorflow as tf
from tensorflow import keras
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

if not os.path.exists("saved_model"):
    os.makedirs("saved_model")

(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

x_train = x_train / 255.0
x_test = x_test / 255.0

model = keras.Sequential([
    keras.layers.Flatten(input_shape=(28, 28)),
    keras.layers.Dense(128, activation='relu'),
    keras.layers.Dense(10, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.fit(x_train, y_train, epochs=5)

test_loss, test_accuracy = model.evaluate(x_test, y_test)
print("Test Accuracy:", test_accuracy)

model.save("saved_model/mnist_model.h5")

def predict_image(image_path):
    img = Image.open(image_path).convert('L')
    img = img.resize((28, 28))
    img_array = np.array(img)
    img_array = 255 - img_array
    img_array = img_array / 255.0
    img_array = img_array.reshape(1, 28, 28)
    prediction = model.predict(img_array)
    predicted_label = np.argmax(prediction)
    plt.imshow(img_array[0], cmap='gray')
    plt.title(f"Predicted Digit: {predicted_label}")
    plt.show()
    print("Prediction:", predicted_label)

image_path = "sample_digit.png"

if os.path.exists(image_path):
    predict_image(image_path)
else:
    print("Place a 28x28 digit image named 'sample_digit.png' inside this folder to test prediction.")
