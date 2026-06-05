"""
Q)The Modified National Institute of Standards and Technology (MNIST) database includes adataset that contains approximately 60,000 training images and 10,000 testing images of  handwritten digits. Implement Artificial Neural Network (ANN) to train neural network, andthen use the test dataset to look at its accuracy. Finally, give your own handwritten digit to check the predictions by trained model.

import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.datasets import mnist
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import os

# ==========================
# LOAD MNIST DATASET
# ==========================
print("Loading MNIST Dataset...")

(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Normalize
x_train = x_train / 255.0
x_test = x_test / 255.0

# ==========================
# BUILD ANN MODEL
# ==========================
model = Sequential([
    Flatten(input_shape=(28, 28)),
    Dense(128, activation='relu'),
    Dense(64, activation='relu'),
    Dense(10, activation='softmax')
])

# Compile
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# ==========================
# TRAIN MODEL
# ==========================
print("Training Model...")

model.fit(
    x_train,
    y_train,
    epochs=5,
    validation_split=0.1
)

# ==========================
# TEST MODEL
# ==========================
loss, accuracy = model.evaluate(x_test, y_test)

print("\n==========================")
print("Test Accuracy:", round(accuracy * 100, 2), "%")
print("==========================")

# ==========================
# SAVE MODEL
# ==========================
model.save("mnist_ann_model.h5")

print("Model saved as mnist_ann_model.h5")

# ==========================
# SHOW SAMPLE PREDICTIONS
# ==========================
predictions = model.predict(x_test)

for i in range(5):
    plt.imshow(x_test[i], cmap="gray")
    plt.title(
        f"Actual: {y_test[i]} | Predicted: {np.argmax(predictions[i])}"
    )
    plt.show()

# ==========================
# TEST OWN HANDWRITTEN IMAGE
# ==========================

if os.path.exists("digit.png"):

    print("\nChecking your handwritten digit...")

    img = Image.open("digit.png").convert("L")

    img = img.resize((28, 28))

    img_array = np.array(img)

    # Invert colors
    img_array = 255 - img_array

    img_array = img_array / 255.0

    plt.imshow(img_array, cmap="gray")
    plt.title("Your Handwritten Digit")
    plt.show()

    img_array = img_array.reshape(1, 28, 28)

    prediction = model.predict(img_array)

    digit = np.argmax(prediction)

    print("\nPredicted Digit =", digit)

else:
    print("\nNo digit.png found.")
    print("Create a handwritten digit image and save it as digit.png")
import tensorflow as tf

Q)Use Convolutional Neural Network (CNN) to do handwritten digits classification usingMNIST dataset. We already use ANN for digit classification. You need to modify the code touse CNN. Check how accuracy improve fast by CNN and figure out how CNN can be a betterchoice for doing image classification compared to ANN. Shows the result by comparingConfusion Matrix and Classification report.

from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# ==========================
# LOAD DATASET
# ==========================
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Normalize
x_train = x_train / 255.0
x_test = x_test / 255.0

# Reshape for CNN
x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)

# ==========================
# CNN MODEL
# ==========================
model = Sequential([
    
    Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
    MaxPooling2D((2,2)),
    
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D((2,2)),
    
    Flatten(),
    
    Dense(128, activation='relu'),
    Dropout(0.3),
    
    Dense(10, activation='softmax')
])

# Compile
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# ==========================
# TRAIN MODEL
# ==========================
history = model.fit(
    x_train,
    y_train,
    epochs=5,
    validation_split=0.1
)

# ==========================
# EVALUATE
# ==========================
loss, accuracy = model.evaluate(x_test, y_test)

print("\nCNN Accuracy =", round(accuracy*100,2), "%")

# ==========================
# PREDICTIONS
# ==========================
y_pred_prob = model.predict(x_test)

y_pred = np.argmax(y_pred_prob, axis=1)

# ==========================
# CONFUSION MATRIX
# ==========================
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(10,8))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues'
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ==========================
# CLASSIFICATION REPORT
# ==========================
print("\nClassification Report\n")

print(
    classification_report(
        y_test,
        y_pred
    )
)

# ==========================
# SHOW SAMPLE PREDICTIONS
# ==========================
for i in range(5):

    plt.imshow(
        x_test[i].reshape(28,28),
        cmap='gray'
    )

    plt.title(
        f"Actual: {y_test[i]}  Predicted: {y_pred[i]}"
    )

    plt.show()
import tensorflow as tf

Q)Implement Artificial Neural Network (ANN) on CIFAR10 dataset.

from tensorflow.keras.datasets import cifar10
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten
import matplotlib.pyplot as plt
import numpy as np

# ==========================
# LOAD CIFAR-10 DATASET
# ==========================
(x_train, y_train), (x_test, y_test) = cifar10.load_data()

# Normalize pixel values
x_train = x_train / 255.0
x_test = x_test / 255.0

# Class Names
class_names = [
    'Airplane', 'Automobile', 'Bird', 'Cat', 'Deer',
    'Dog', 'Frog', 'Horse', 'Ship', 'Truck'
]

# ==========================
# BUILD ANN MODEL
# ==========================
model = Sequential([
    
    Flatten(input_shape=(32, 32, 3)),
    
    Dense(512, activation='relu'),
    Dense(256, activation='relu'),
    
    Dense(10, activation='softmax')
])

# ==========================
# COMPILE MODEL
# ==========================
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# ==========================
# TRAIN MODEL
# ==========================
history = model.fit(
    x_train,
    y_train,
    epochs=10,
    validation_split=0.1,
    batch_size=64
)

# ==========================
# TEST MODEL
# ==========================
loss, accuracy = model.evaluate(x_test, y_test)

print("\nTest Accuracy:", round(accuracy * 100, 2), "%")

# ==========================
# PREDICTIONS
# ==========================
predictions = model.predict(x_test)

# ==========================
# SHOW SAMPLE RESULTS
# ==========================
for i in range(5):

    plt.imshow(x_test[i])

    actual = class_names[y_test[i][0]]
    predicted = class_names[np.argmax(predictions[i])]

    plt.title(
        f"Actual: {actual}\nPredicted: {predicted}"
    )

    plt.axis("off")
    plt.show()

# ==========================
# SAVE MODEL
# ==========================
model.save("cifar10_ann_model.h5")

print("Model Saved Successfully!")
import tensorflow as tf


Q)Implement Convolutional Neural Network (CNN) on CIFAR10 dataset.

from tensorflow.keras.datasets import cifar10
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# ==========================
# LOAD CIFAR-10 DATASET
# ==========================
(x_train, y_train), (x_test, y_test) = cifar10.load_data()

# Normalize
x_train = x_train / 255.0
x_test = x_test / 255.0

# Class Labels
classes = [
    "Airplane", "Automobile", "Bird", "Cat", "Deer",
    "Dog", "Frog", "Horse", "Ship", "Truck"
]

# ==========================
# CNN MODEL
# ==========================
model = Sequential([

    Conv2D(32, (3,3), activation='relu',
           padding='same',
           input_shape=(32,32,3)),
    BatchNormalization(),
    MaxPooling2D((2,2)),

    Conv2D(64, (3,3), activation='relu',
           padding='same'),
    BatchNormalization(),
    MaxPooling2D((2,2)),

    Conv2D(128, (3,3), activation='relu',
           padding='same'),
    BatchNormalization(),
    MaxPooling2D((2,2)),

    Flatten(),

    Dense(256, activation='relu'),
    Dropout(0.5),

    Dense(10, activation='softmax')
])

# ==========================
# COMPILE MODEL
# ==========================
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# ==========================
# TRAIN MODEL
# ==========================
history = model.fit(
    x_train,
    y_train,
    epochs=10,
    batch_size=64,
    validation_split=0.1
)

# ==========================
# EVALUATE MODEL
# ==========================
loss, accuracy = model.evaluate(x_test, y_test)

print("\n========================")
print("CNN Accuracy =", round(accuracy*100,2), "%")
print("========================")

# ==========================
# PREDICTIONS
# ==========================
y_pred_prob = model.predict(x_test)

y_pred = np.argmax(y_pred_prob, axis=1)

# ==========================
# CONFUSION MATRIX
# ==========================
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(10,8))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues'
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ==========================
# CLASSIFICATION REPORT
# ==========================
print("\nClassification Report\n")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=classes
    )
)

# ==========================
# DISPLAY SAMPLE PREDICTIONS
# ==========================
for i in range(5):

    plt.imshow(x_test[i])

    actual = classes[y_test[i][0]]
    predicted = classes[y_pred[i]]

    plt.title(
        f"Actual: {actual}\nPredicted: {predicted}"
    )

    plt.axis("off")
    plt.show()

# ==========================
# SAVE MODEL
# ==========================
model.save("cifar10_cnn_model.h5")

print("Model Saved Successfully!")"""