"""Press Space to compare one frame locally. No camera frames are saved."""
import cv2
import numpy as np
from extract import PHOTOS, ROOT, extract

# Demo only. This cutoff has not been tested against other people.
THRESHOLD = 0.50


def make_reference(vectors):
    average = vectors.mean(axis=0)
    length = np.linalg.norm(average)
    if average.shape != (128,) or not np.isfinite(length) or length == 0:
        raise ValueError("Invalid reference. Check embeddings.npz.")
    return average / length


def compare(vector, reference):
    # Both vectors have length 1, so the dot product equals cosine similarity.
    score = float(np.dot(vector, reference))
    label = "Possible match: Reference" if score >= THRESHOLD else "No match"
    return label, score


def load_models():
    folder = ROOT / "models"
    detector = cv2.FaceDetectorYN.create(
        str(folder / "face_detection_yunet_2023mar.onnx"), "", (320, 320), 0.8)
    recognizer = cv2.FaceRecognizerSF.create(
        str(folder / "face_recognition_sface_2021dec.onnx"), "")
    return detector, recognizer


def main():
    with np.load(PHOTOS / "embeddings.npz") as data:
        reference = make_reference(data["embeddings"])
    detector, recognizer = load_models()
    camera = cv2.VideoCapture(0)
    message = "Face the camera alone"
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                raise SystemExit("Camera unavailable. Close other camera apps and try again.")
            preview = frame.copy()
            for y, line in [(32, "SPACE: test one frame   Q: quit"), (66, message)]:
                cv2.putText(preview, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 255, 255), 2)
            cv2.imshow("Face matching", preview)
            key = cv2.waitKey(10) & 255
            if key in (27, ord("q"), ord("Q")):
                break
            if key == 32:
                vector = extract(frame, detector, recognizer)
                if vector is None:
                    message = "Try again with one clear face"
                else:
                    label, score = compare(vector, reference)
                    message = f"Last test: {label} | score {score:.3f}"
                print(message, flush=True)
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
