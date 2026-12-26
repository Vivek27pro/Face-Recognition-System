"""Live local face matching. Press Q to exit. No frames are saved."""
import cv2
import numpy as np
from match import PHOTOS, THRESHOLD, load_models, make_reference


def read_faces(frame, detector, recognizer):
    height, width = frame.shape[:2]
    detector.setInputSize((width, height))
    _, faces = detector.detect(frame)
    results = []
    for face in ([] if faces is None else faces):
        aligned = recognizer.alignCrop(frame, face)
        vector = recognizer.feature(aligned).flatten()
        length = np.linalg.norm(vector)
        if np.isfinite(length) and length > 0:
            results.append((tuple(map(int, face[:4])), vector / length))
    return results


def update(faces, previous, reference):
    # Keep a short score history only for nearby, visually similar faces.
    current = []
    available = list(previous)
    for box, vector in faces:
        x, y, w, h = box
        score = float(vector @ reference)
        history = []
        candidates = []
        for i, (old_box, old_vector, scores) in enumerate(available):
            a, b, c, d = old_box
            distance = np.hypot(x + w/2 - a - c/2, y + h/2 - b - d/2)
            if distance < min(w, c) * 0.5 and vector @ old_vector >= 0.6:
                candidates.append((distance, i))
        if len(candidates) == 1:
            history = available.pop(candidates[0][1])[2]
        current.append((box, vector, history[-4:] + [score]))
    return current


def label(scores):
    score = float(np.median(scores))
    if len(scores) < 3:
        return "Checking", (0, 220, 255)
    if score >= THRESHOLD:
        return f"Reference? {score:.3f}", (0, 255, 0)
    return f"Unknown {score:.3f}", (0, 0, 255)


def main():
    with np.load(PHOTOS / "embeddings.npz") as data:
        reference = make_reference(data["embeddings"])
    detector, recognizer = load_models()
    camera = cv2.VideoCapture(0)
    title = "Live recognition - Q to quit"
    tracks = []
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                raise SystemExit("Cannot read camera. Close other camera apps and retry.")
            height, width = frame.shape[:2]
            if width > 800:
                frame = cv2.resize(frame, (800, round(height * 800 / width)))
            faces = read_faces(frame, detector, recognizer)
            tracks = update(faces, tracks, reference)
            for (x, y, w, h), _, scores in tracks:
                text, color = label(scores)
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                pos = (max(0, min(x, frame.shape[1]-190)), max(24, y-8))
                cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
            cv2.imshow(title, frame)
            if cv2.waitKey(1) & 255 in (27, ord("q"), ord("Q")):
                break
            if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
