# 1. 데이터 가져오기
import matplotlib.pyplot as plt
import tensorflow as tf
import cv2 as cv

(train_images, train_labels), (test_images, test_labels) = tf.keras.datasets.mnist.load_data()

# 2. 전처리 (2차원 유지 + 채널 추가)
X_train = train_images.reshape(60000, 28, 28, 1) / 255.0
X_test = test_images.reshape(10000, 28, 28, 1) / 255.0

# 3. CNN 신경망 구축
model_mnist_AI = tf.keras.Sequential()
model_mnist_AI.add(tf.keras.Input((28, 28, 1)))
model_mnist_AI.add(tf.keras.layers.Conv2D(32, (3, 3), activation="relu"))
model_mnist_AI.add(tf.keras.layers.MaxPooling2D((2, 2)))
model_mnist_AI.add(tf.keras.layers.Conv2D(64, (3, 3), activation="relu"))
model_mnist_AI.add(tf.keras.layers.MaxPooling2D((2, 2)))
model_mnist_AI.add(tf.keras.layers.Flatten())
model_mnist_AI.add(tf.keras.layers.Dense(64, activation="relu"))
model_mnist_AI.add(tf.keras.layers.Dense(10, activation="softmax"))

# 4. 컴파일 & 학습
model_mnist_AI.summary()
model_mnist_AI.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
model_mnist_AI.fit(X_train, train_labels, epochs=10)
model_mnist_AI.evaluate(X_test, test_labels)

# 5. 직접 만든 이미지 예측
number2 = cv.imread('num2.jpg', cv.IMREAD_GRAYSCALE)
number2 = cv.resize(number2, (28, 28))
number2 = 255 - number2
number2 = number2 / 255.0

plt.imshow(number2, cmap="Greys")
plt.title("Input Image")
plt.show()

number2 = number2.reshape(1, 28, 28, 1)
pred = model_mnist_AI.predict(number2)
print("추정된 숫자 =", pred.argmax())