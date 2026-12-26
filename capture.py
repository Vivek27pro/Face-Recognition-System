"""Collect 50 local face crops. Space starts or pauses, Q quits."""
from pathlib import Path
from time import monotonic

import cv2

FOLDER = Path(__file__).resolve().parent / "dataset" / "Reference"
TARGET = 50


def main():
    detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    if detector.empty():
        raise RuntimeError("Could not load the face detector.")

    FOLDER.mkdir(parents=True, exist_ok=True)
    pending = [FOLDER / f"face_{i:02}.jpg" for i in range(1, TARGET + 1)]
    pending = [path for path in pending if not path.exists()]
    if not pending:
        print("All 50 images already exist in", FOLDER)
        return

    recording = False
    next_save = 0
    camera = cv2.VideoCapture(0)
    try:
        while pending:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("Cannot read camera. Close other camera apps and retry.")

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = detector.detectMultiScale(gray, 1.1, 5, minSize=(120, 120))
            status = "SPACE to start"
            if len(faces) != 1:
                recording = False
                status = "Show exactly one face, then press SPACE"
            else:
                x, y, w, h = map(int, faces[0])
                if recording:
                    status = "Saving - SPACE to pause"
                    if monotonic() >= next_save:
                        # Keep a margin around the face. Crop before drawing the box.
                        pad = w // 4
                        crop = frame[max(0, y-pad):y+h+pad, max(0, x-pad):x+w+pad]
                        if not cv2.imwrite(str(pending[0]), crop):
                            raise OSError(f"Could not save {pending[0]}")
                        pending.pop(0)
                        next_save = monotonic() + 0.5
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

            label = f"{TARGET-len(pending)}/{TARGET}  {status}  | Q quits"
            cv2.putText(frame, label, (10, 32), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 255), 2)
            cv2.imshow("Face capture", frame)
            key = cv2.waitKey(1) & 255
            if key in (ord("q"), ord("Q"), 27):
                break
            if key == 32 and len(faces) == 1:
                recording = not recording
    finally:
        camera.release()
        cv2.destroyAllWindows()
    print(f"{TARGET-len(pending)}/{TARGET} images in {FOLDER}")


if __name__ == "__main__":
    main()
