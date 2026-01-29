import cv2

def draw_boxes(img, boxes, color=(0, 255, 0)):
    """
    boxes: list of dict: {x1,y1,x2,y2,label,conf}
    """
    out = img.copy()
    for b in boxes:
        x1, y1, x2, y2 = map(int, [b["x1"], b["y1"], b["x2"], b["y2"]])
        label = b.get("label", "obj")
        conf = b.get("conf", 0.0)
        text = f"{label} {conf:.2f}"

        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(out, text, (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    return out
