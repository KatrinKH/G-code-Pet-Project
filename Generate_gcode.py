import cv2
import numpy as np

# ===== Настройки файлов =====
input_binary_path = "output_binary.jpg"  # бинарное изображение
output_gcode_path = "output.gcode"        # итоговый G-код

# ===== Настройки G-кода =====
scale = 0.2        # мм на пиксель
laser_on = "M3 S255"
laser_off = "M5"
feed_rate = 800    # мм/мин
min_contour_area = 5  # минимальная площадь контура в пикселях

# ===== ШАГ 1: Загрузка бинарного изображения =====
binary_image = cv2.imread(input_binary_path, cv2.IMREAD_GRAYSCALE)

# Инвертируем: линии черные, фон белый
binary_inv = cv2.bitwise_not(binary_image)

# Морфологическое открытие для удаления мелких шумов
kernel = np.ones((2, 2), np.uint8)
binary_inv = cv2.morphologyEx(binary_inv, cv2.MORPH_OPEN, kernel)

height, width = binary_inv.shape

# ===== ШАГ 2: Поиск контуров =====
contours, _ = cv2.findContours(binary_inv, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

# Фильтруем мелкие контуры
contours = [c for c in contours if cv2.contourArea(c) >= min_contour_area]

# ===== ШАГ 3: Смещение контуров для 0,0 =====
if contours:
    all_points = np.vstack([c[:,0,:] for c in contours])
    min_x, min_y = np.min(all_points, axis=0)
else:
    min_x, min_y = 0, 0

# ===== ШАГ 4: Генерация G-кода =====
gcode = [
    "G21 ; мм",
    "G90 ; абсолютные координаты",
    f"G1 F{feed_rate} ; скорость работы"
]

for contour in contours:
    # Сглаживание контура
    epsilon = 0.01 * cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, epsilon, True)

    for i, point in enumerate(approx):
        x_pixel = point[0][0] - min_x
        y_pixel = point[0][1] - min_y
        x_mm = x_pixel * scale
        y_mm = (height - y_pixel - min_y) * scale  # инвертируем Y для станка

        if i == 0:
            gcode.append(f"G0 X{x_mm:.2f} Y{y_mm:.2f}")  # быстрое перемещение
            gcode.append(laser_on)                        # включаем инструмент
        else:
            gcode.append(f"G1 X{x_mm:.2f} Y{y_mm:.2f}")  # движение по линии
    gcode.append(laser_off)  # выключаем после контура

# ===== ШАГ 5: Сохраняем G-код =====
with open(output_gcode_path, "w") as f:
    f.write("\n".join(gcode))

print(f"G-код успешно сохранен в {output_gcode_path}")
