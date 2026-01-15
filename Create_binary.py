import cv2
import numpy as np

# Пути к файлам
input_image_path = "picture/bee.jpg"
output_gray_path = "result/output_gray.jpg"
output_binary_path = "result/output_binary.jpg"

# Загружаем изображение
image = cv2.imread(input_image_path)

# Преобразуем в оттенки серого
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Локальное выравнивание контраста
clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
gray_clahe = clahe.apply(gray)

# Убираем точечные шумы медианным фильтром
denoised = cv2.medianBlur(gray_clahe, 3)

cv2.imwrite(output_gray_path, denoised)

# --- Этапы бинаризации ---

# 1. Адаптивная
adaptive_bin = cv2.adaptiveThreshold(
    denoised, 255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY, 21, 10
)

# 2. Глобальная бинаризация Оцу
_, otsu_bin = cv2.threshold(
    denoised, 0, 255,
    cv2.THRESH_BINARY + cv2.THRESH_OTSU
)

# 3. Выделение границ с помощью Canny — хорошо для мелких деталей
edges = cv2.Canny(denoised, 50, 150)

# Увеличиваем толщину границ
edges_dilated = cv2.dilate(edges, np.ones((2, 2), np.uint8), iterations=1)

# 4. Объединяем результаты (логическое ИЛИ)
combined = cv2.bitwise_or(adaptive_bin, otsu_bin)
combined = cv2.bitwise_or(combined, edges_dilated)

# --- Инверсия для белого фона ---
if np.mean(combined) < 127:
    combined = cv2.bitwise_not(combined)

# Легкая морфология для очистки шума, не роняем детали
kernel = np.ones((1, 1), np.uint8)  # Очень маленькое ядро!
cleaned = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel, iterations=1)

cv2.imwrite(output_binary_path, cleaned)
print(f"Бинарное изображение с очень хорошими деталями сохранено как {output_binary_path}")
