import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# ── 1. 모델 학습 ──
digits = datasets.load_digits()

(X_train, X_test, y_train, y_test) = train_test_split(
    np.array(digits.data), digits.target,
    test_size=0.3, random_state=42
)

k = 5
knn = KNeighborsClassifier(n_neighbors=k)
knn.fit(X_train, y_train)

predictions = knn.predict(X_test)
print("EVALUATION ON TESTING DATA")
print(classification_report(y_test, predictions))

# ── 2. 직접 만든 이미지 전처리 ──
number2 = cv2.imread("number2.jpg", cv2.IMREAD_GRAYSCALE)

# 8x8로 리사이즈 (digits 데이터셋과 동일한 크기)
resized = cv2.resize(number2, (8, 8), interpolation=cv2.INTER_AREA)

# digits 데이터셋은 흰 배경에 검은 글씨가 아니라
# 검은 배경에 흰 글씨 (값이 클수록 밝음) 이므로 반전
resized = 255 - resized

# 0~16 범위로 스케일링 (digits 데이터셋의 값 범위)
resized = resized / 255.0 * 16.0

# 전처리 결과 확인
plt.imshow(resized, cmap=plt.cm.gray_r, interpolation='nearest')
plt.title("Input Image (8x8)")
plt.show()

# ── 3. 예측 ──
# 1차원으로 펼쳐서 모델에 입력 (8x8 → 64)
input_data = resized.reshape(1, -1)

result = knn.predict(input_data)
print(f"예측 결과: {result[0]}")