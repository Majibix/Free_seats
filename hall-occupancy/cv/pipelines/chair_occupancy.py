import time
from pathlib import Path
import cv2

from cv.models.loader import get_model
from cv.utils.visualize import draw_boxes


def _intersection_area(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    iw = max(0.0, inter_x2 - inter_x1)
    ih = max(0.0, inter_y2 - inter_y1)
    return iw * ih


def _area(box) -> float:
    x1, y1, x2, y2 = box
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _ioa(inter_area: float, chair_box) -> float:
    chair_area = _area(chair_box)
    return (inter_area / chair_area) if chair_area > 0 else 0.0


def _point_in_box(px, py, box) -> bool:
    x1, y1, x2, y2 = box
    return (x1 <= px <= x2) and (y1 <= py <= y2)


def _expand_box(box, scale: float = 1.10):
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    w = (x2 - x1) * scale
    h = (y2 - y1) * scale
    return (cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0)


def run_chair_occupancy(
    image_path: str,
    output_path: str,
    conf: float = 0.15,

    # Порог по IoA: пересечение / площадь стула.
    # Можно чуть поднять, чтобы не цепляло соседние стулья
    ioa_for_occupied: float = 0.18,

    # Использовать нижнюю точку человека как дополнительный сигнал
    use_bottom_center: bool = True,

    # Насколько расширяем стул для "точки"
    chair_expand_scale: float = 1.10
):
    """
    Детект: chair + person (COCO).
    НОВАЯ логика: каждому человеку сопоставляем ОДИН лучший стул (one-to-one).
    Это устраняет ситуацию, когда человек "занимает" соседний стул по ошибке.
    """
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Не удалось прочитать изображение: {image_path}")

    model = get_model()

    t0 = time.perf_counter()
    res = model.predict(source=img, conf=conf, verbose=False)
    t1 = time.perf_counter()
    inference_ms = round((t1 - t0) * 1000.0, 2)

    r0 = res[0]
    names = r0.names

    chairs = []   # (x1,y1,x2,y2,conf)
    persons = []  # (x1,y1,x2,y2,conf)
    detections = []

    if r0.boxes is not None and len(r0.boxes) > 0:
        xyxy = r0.boxes.xyxy.cpu().numpy()
        confs = r0.boxes.conf.cpu().numpy()
        clss = r0.boxes.cls.cpu().numpy().astype(int)

        for (x1, y1, x2, y2), c, cls_id in zip(xyxy, confs, clss):
            label = names.get(int(cls_id), str(cls_id))
            detections.append({
                "x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2),
                "label": label, "conf": float(c)
            })

            if label == "chair":
                chairs.append((float(x1), float(y1), float(x2), float(y2), float(c)))
            elif label == "person":
                persons.append((float(x1), float(y1), float(x2), float(y2), float(c)))

    chairs_detected = len(chairs)
    people_detected = len(persons)

    # ===== сопоставление person -> chair (one-to-one) =====
    occupied_idx = set()
    used_chairs = set()

    for p in persons:
        p_box = p[:4]
        px = (p_box[0] + p_box[2]) / 2.0
        py = p_box[3]  # низ человека

        best_score = 0.0
        best_chair_i = None

        for i, ch in enumerate(chairs):
            if i in used_chairs:
                continue

            ch_box = ch[:4]
            ch_box_exp = _expand_box(ch_box, chair_expand_scale)

            inter = _intersection_area(ch_box, p_box)
            ioa_val = _ioa(inter, ch_box)

            # базовый скор: IoA
            score = ioa_val

            # бонус, если нижняя точка человека попадает в (слегка расширенный) стул
            if use_bottom_center and _point_in_box(px, py, ch_box_exp):
                score += 0.25

            # фильтр "вообще есть связь": либо IoA заметный, либо точка попала
            linked = (ioa_val >= ioa_for_occupied) or (use_bottom_center and _point_in_box(px, py, ch_box_exp))

            if linked and score > best_score:
                best_score = score
                best_chair_i = i

        if best_chair_i is not None:
            # назначили человеку лучший стул
            occupied_idx.add(best_chair_i)
            used_chairs.add(best_chair_i)

    occupied_chairs = len(occupied_idx)
    free_chairs = max(0, chairs_detected - occupied_chairs)
    occupancy_percent = round((occupied_chairs / chairs_detected) * 100, 1) if chairs_detected > 0 else 0.0

    # ===== визуализация =====
    chair_boxes = []
    occ_boxes = []
    person_boxes = []

    for i, (x1, y1, x2, y2, c) in enumerate(chairs):
        box = {"x1": x1, "y1": y1, "x2": x2, "y2": y2, "label": "chair", "conf": c}
        if i in occupied_idx:
            occ_boxes.append(box)      # красные: занятые
        else:
            chair_boxes.append(box)    # зелёные: свободные

    for (x1, y1, x2, y2, c) in persons:
        person_boxes.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2, "label": "person", "conf": c})

    out = img
    out = draw_boxes(out, chair_boxes, color=(0, 255, 0))
    out = draw_boxes(out, occ_boxes, color=(0, 0, 255))
    out = draw_boxes(out, person_boxes, color=(255, 0, 0))

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), out)

    return {
        "chairs_detected": chairs_detected,
        "people_detected": people_detected,
        "occupied_chairs": occupied_chairs,
        "free_chairs": free_chairs,
        "occupancy_percent": occupancy_percent,
        "inference_ms": inference_ms,
        "detections": detections,
    }
