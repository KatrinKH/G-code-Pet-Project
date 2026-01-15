import cv2
import numpy as np

# Путь к изображению
input_image_path = "picture/frog.jpg"
image = cv2.imread(input_image_path)
if image is None:
    raise FileNotFoundError(f"Не удалось загрузить изображение: {input_image_path}")

# Предобработка
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
denoised = cv2.medianBlur(gray, 3)
base_image = denoised.copy()
orig_h, orig_w = base_image.shape

# Размеры отображения
SLOT_WIDTH = orig_w
SLOT_HEIGHT = orig_h
WINDOW_WIDTH = SLOT_WIDTH * 2
WINDOW_HEIGHT = SLOT_HEIGHT

# Глобальные переменные для текущего бинарного изображения и параметров
current_params = None


def generate_gcode():
    """Генерация G-code из бинарного изображения с текущими параметрами"""
    if current_params is None:
        print("Сначала настройте изображение!")
        return

    print("\nГенерация G-code из полного изображения с текущими настройками...")

    # Применяем параметры к полному исходному изображению
    brightness = current_params['Brightness'] - 50
    contrast = current_params['Contrast'] / 100.0
    sharpness = current_params['Sharpness']
    method = current_params['Method']
    thresh_val = current_params['Threshold']
    block_size = current_params['BlockSize']
    c_val = current_params['C']
    canny_low = current_params['CannyLow']
    canny_high = current_params['CannyHigh']
    invert = current_params['Invert']

    # Применяем все эффекты к полному изображению
    img_adj = cv2.convertScaleAbs(base_image, alpha=contrast, beta=brightness)

    # Применяем резкость
    if sharpness > 0:
        kernel = np.array([[-1, -1, -1],
                           [-1, 9 + sharpness / 10.0, -1],
                           [-1, -1, -1]], dtype=np.float32)
        img_adj = cv2.filter2D(img_adj, -1, kernel)

    # Применяем выбранный метод бинаризации
    if method == 0:  # Глобальная
        _, binary_full = cv2.threshold(img_adj, thresh_val, 255, cv2.THRESH_BINARY)
    elif method == 1:  # Адаптивная
        if block_size % 2 == 0:
            block_size += 1
        binary_full = cv2.adaptiveThreshold(img_adj, 255,
                                           cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                           cv2.THRESH_BINARY, block_size, c_val)
    elif method == 2:  # Объединение
        _, global_bin = cv2.threshold(img_adj, thresh_val, 255, cv2.THRESH_BINARY)
        if block_size % 2 == 0:
            block_size += 1
        adaptive_bin = cv2.adaptiveThreshold(img_adj, 255,
                                             cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                             cv2.THRESH_BINARY, block_size, c_val)
        binary_full = cv2.bitwise_or(global_bin, adaptive_bin)
    elif method == 3:  # Canny + Adaptive
        edges = cv2.Canny(img_adj, canny_low, canny_high)
        if block_size % 2 == 0:
            block_size += 1
        adaptive_bin = cv2.adaptiveThreshold(img_adj, 255,
                                             cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                             cv2.THRESH_BINARY, block_size, c_val)
        binary_full = cv2.bitwise_or(adaptive_bin, edges)
    else:
        _, binary_full = cv2.threshold(img_adj, 127, 255, cv2.THRESH_BINARY)

    # Инверсия
    if invert:
        binary_full = cv2.bitwise_not(binary_full)

    # Параметры для G-code
    pixel_size = 0.1  # мм на пиксель
    travel_height = 5.0  # высота перемещения (мм)
    work_height = 1.0  # рабочая высота (мм)
    feed_rate = 1000  # скорость перемещения (мм/мин)
    plunge_rate = 500  # скорость погружения (мм/мин)

    # Получаем контуры из полного изображения
    contours, hierarchy = cv2.findContours(binary_full, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    if len(contours) == 0:
        print("Нет контуров для обработки!")
        return

    print(f"Найдено контуров: {len(contours)}")

    # Создаем имя файла с параметрами
    filename = f"output_scale{current_params['Scale']}_method{method}.gcode"

    # Заголовок G-code
    gcode = []
    gcode.append("; G-code generated from binary image")
    gcode.append(f"; Original image: {input_image_path}")
    gcode.append(f"; Image size: {orig_w}x{orig_h} pixels")
    gcode.append("; Processing parameters:")
    gcode.append(f"; Scale: {current_params['Scale']}%")
    gcode.append(f"; Brightness: {current_params['Brightness']}")
    gcode.append(f"; Contrast: {contrast:.2f}")
    gcode.append(f"; Sharpness: {sharpness}")
    gcode.append(f"; Method: {method} ({['Global', 'Adaptive', 'OR', 'Canny+Adaptive'][method]})")
    gcode.append(f"; Threshold: {thresh_val}")
    gcode.append(f"; BlockSize: {block_size}")
    gcode.append(f"; C: {c_val}")
    gcode.append(f"; Invert: {invert}")
    gcode.append(f"; Pixel size: {pixel_size} mm")
    gcode.append("")

    # Начальные команды
    gcode.append("G21 ; Set units to millimeters")
    gcode.append("G90 ; Absolute positioning")
    gcode.append("G94 ; Units per minute")
    gcode.append("G17 ; XY plane selection")
    gcode.append("G28 ; Home all axes")
    gcode.append("")

    # Поднимаем инструмент
    gcode.append(f"G0 Z{travel_height:.3f} F{feed_rate}")
    gcode.append("")

    # Отладочная информация
    print("Обработка контуров...")
    total_points = 0

    # Обрабатываем каждый контур
    for i, contour in enumerate(contours):
        if len(contour) < 3:
            continue

        # Пропускаем слишком маленькие контуры
        area = cv2.contourArea(contour)
        if area < 10:  # минимальная площадь
            continue

        gcode.append(f"; Contour {i+1}, points: {len(contour)}, area: {area:.1f} px²")

        # Перемещаемся к началу контура
        start_x = contour[0][0][0] * pixel_size
        start_y = (orig_h - contour[0][0][1]) * pixel_size  # Инвертируем Y

        gcode.append(f"G0 X{start_x:.3f} Y{start_y:.3f} F{feed_rate}")
        gcode.append(f"G1 Z{work_height:.3f} F{plunge_rate}")

        # Проходим по всем точкам контура
        for j, point in enumerate(contour):
            x = point[0][0] * pixel_size
            y = (orig_h - point[0][1]) * pixel_size  # Инвертируем Y

            if j == 0:
                gcode.append(f"G1 X{x:.3f} Y{y:.3f} F{feed_rate}")
            else:
                gcode.append(f"X{x:.3f} Y{y:.3f}")

        # Замыкаем контур (возвращаемся к начальной точке)
        gcode.append(f"X{start_x:.3f} Y{start_y:.3f}")

        # Поднимаем инструмент
        gcode.append(f"G0 Z{travel_height:.3f} F{feed_rate}")
        gcode.append("")

        total_points += len(contour)

    # Завершающие команды
    gcode.append("; Return to home")
    gcode.append("G28 ; Home all axes")
    gcode.append("M30 ; Program end")

    # Сохраняем в файл
    with open(filename, 'w', encoding='utf-8') as f:
        f.write('\n'.join(gcode))

    print(f"✓ G-code сохранен в файл: {filename}")
    print(f"✓ Обработано контуров: {len(contours)}")
    print(f"✓ Всего точек: {total_points}")
    print(f"✓ Размер области: {orig_w * pixel_size:.1f} x {orig_h * pixel_size:.1f} мм")

    # Визуализация для проверки
    preview = cv2.cvtColor(binary_full, cv2.COLOR_GRAY2BGR)
    cv2.drawContours(preview, contours, -1, (0, 255, 0), 2)

    # Добавляем информацию на превью
    cv2.putText(preview, f"Contours: {len(contours)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(preview, f"File: {filename}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # Показываем превью в масштабе
    preview_resized = cv2.resize(preview, (800, 600))
    cv2.imshow("G-code Preview (Full Image)", preview_resized)
    cv2.waitKey(1000)  # Показываем 1 секунду

    return filename


def apply_sharpness(img, sharp_val):
    if sharp_val <= 0:
        return img
    kernel = np.array([[-1, -1, -1],
                       [-1, 9 + sharp_val / 10.0, -1],
                       [-1, -1, -1]], dtype=np.float32)
    return cv2.filter2D(img, -1, kernel)


def place_in_slot(img, slot_h, slot_w):
    slot = np.zeros((slot_h, slot_w, 3), dtype=np.uint8)
    h, w = img.shape[:2]
    w = min(w, slot_w)
    h = min(h, slot_h)
    img = img[:h, :w]
    x = (slot_w - w) // 2
    y = (slot_h - h) // 2
    slot[y:y+h, x:x+w] = img
    return slot


def update_display(val=None):
    global current_params

    # === Основные эффекты ===
    scale_percent = cv2.getTrackbarPos('Scale', 'Controls')
    brightness = cv2.getTrackbarPos('Brightness', 'Controls')
    contrast = cv2.getTrackbarPos('Contrast', 'Controls') / 100.0
    sharpness = cv2.getTrackbarPos('Sharpness', 'Controls')

    scale = max(0.1, scale_percent / 100.0)
    img_adj = cv2.convertScaleAbs(base_image, alpha=contrast, beta=brightness - 50)
    img_adj = apply_sharpness(img_adj, sharpness)

    new_w = max(1, int(orig_w * scale))
    new_h = max(1, int(orig_h * scale))
    img_scaled = cv2.resize(img_adj, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # === Параметры бинаризации ===
    method = cv2.getTrackbarPos('Method', 'BinParams')
    thresh_val = cv2.getTrackbarPos('Threshold', 'BinParams')
    block_size_raw = cv2.getTrackbarPos('BlockSize', 'BinParams')
    block_size = max(3, block_size_raw)
    if block_size % 2 == 0:
        block_size += 1
    c_val = cv2.getTrackbarPos('C', 'BinParams')
    canny_low = cv2.getTrackbarPos('CannyLow', 'BinParams')
    canny_high = max(canny_low + 1, cv2.getTrackbarPos('CannyHigh', 'BinParams'))
    invert = cv2.getTrackbarPos('Invert', 'BinParams')

    # === Выбор метода бинаризации ===
    if method == 0:  # Глобальная
        _, binary = cv2.threshold(img_scaled, thresh_val, 255, cv2.THRESH_BINARY)
    elif method == 1:  # Адаптивная
        binary = cv2.adaptiveThreshold(img_scaled, 255,
                                       cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY, block_size, c_val)
    elif method == 2:  # Объединение
        _, global_bin = cv2.threshold(img_scaled, thresh_val, 255, cv2.THRESH_BINARY)
        adaptive_bin = cv2.adaptiveThreshold(img_scaled, 255,
                                             cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                             cv2.THRESH_BINARY, block_size, c_val)
        binary = cv2.bitwise_or(global_bin, adaptive_bin)
    elif method == 3:  # Canny + Adaptive
        edges = cv2.Canny(img_scaled, canny_low, canny_high)
        adaptive_bin = cv2.adaptiveThreshold(img_scaled, 255,
                                             cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                             cv2.THRESH_BINARY, block_size, c_val)
        binary = cv2.bitwise_or(adaptive_bin, edges)
    else:
        _, binary = cv2.threshold(img_scaled, 127, 255, cv2.THRESH_BINARY)

    # === Инверсия ===
    if invert:
        binary = cv2.bitwise_not(binary)

    # Сохраняем текущие параметры
    current_params = {
        'Scale': scale_percent,
        'Brightness': brightness,
        'Contrast': contrast * 100,
        'Sharpness': sharpness,
        'Method': method,
        'Threshold': thresh_val,
        'BlockSize': block_size,
        'C': c_val,
        'CannyLow': canny_low,
        'CannyHigh': canny_high,
        'Invert': invert
    }

    # === Отображение ===
    left_color = cv2.cvtColor(img_scaled, cv2.COLOR_GRAY2BGR)
    left_slot = place_in_slot(left_color, SLOT_HEIGHT, SLOT_WIDTH)

    right_color = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
    right_slot = place_in_slot(right_color, SLOT_HEIGHT, SLOT_WIDTH)

    display = np.hstack((left_slot, right_slot))

    # Добавляем текст с инструкцией
    cv2.putText(display, "Press 'G' to generate G-code from FULL image", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(display, f"Preview scale: {scale_percent}%", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.imshow("Result", display)


# === Основные эффекты ===
cv2.namedWindow("Controls")
cv2.resizeWindow("Controls", 500, 200)
cv2.createTrackbar('Scale', 'Controls', 100, 100, update_display)
cv2.createTrackbar('Brightness', 'Controls', 50, 100, update_display)
cv2.createTrackbar('Contrast', 'Controls', 100, 200, update_display)
cv2.createTrackbar('Sharpness', 'Controls', 0, 100, update_display)

# === Параметры бинаризации (включая Invert) ===
cv2.namedWindow("BinParams")
cv2.resizeWindow("BinParams", 500, 220)
cv2.createTrackbar('Method', 'BinParams', 1, 3, update_display)
cv2.createTrackbar('Threshold', 'BinParams', 127, 255, update_display)
cv2.createTrackbar('BlockSize', 'BinParams', 21, 51, update_display)
cv2.createTrackbar('C', 'BinParams', 10, 50, update_display)
cv2.createTrackbar('CannyLow', 'BinParams', 50, 200, update_display)
cv2.createTrackbar('CannyHigh', 'BinParams', 150, 255, update_display)
cv2.createTrackbar('Invert', 'BinParams', 0, 1, update_display)

# === Окно результата ===
cv2.namedWindow("Result", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Result", WINDOW_WIDTH, WINDOW_HEIGHT)

update_display()

print("=" * 50)
print("КОНВЕРТЕР ИЗОБРАЖЕНИЙ В G-CODE")
print("=" * 50)
print("Управление:")
print("- 'Controls': масштаб, яркость, контраст, чёткость.")
print("- 'BinParams': метод, пороги, Canny, инверсия.")
print("Method: 0=Global, 1=Adaptive, 2=OR, 3=Canny+Adaptive")
print("Invert: 0=обычный, 1=инвертированный")
print("")
print("ВАЖНО: Масштаб ('Scale') влияет только на ПРЕДПРОСМОТР!")
print("       G-code всегда генерируется из ПОЛНОГО изображения!")
print("")
print("Клавиши в окне 'Result':")
print("- 'G' - сгенерировать G-code из ПОЛНОГО изображения")
print("- Любая другая клавиша - выход")
print("=" * 50)

while True:
    key = cv2.waitKey(0) & 0xFF

    if key == ord('g') or key == ord('G'):
        generate_gcode()
        print("\nМожно продолжить настройку или нажать любую клавишу для выхода.")
    else:
        break

cv2.destroyAllWindows()
