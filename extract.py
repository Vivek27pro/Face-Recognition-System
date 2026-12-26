"""Download public models, then process local face photos offline."""
import ssl
import sys
from pathlib import Path
from shutil import copyfileobj
from subprocess import CalledProcessError, run
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.request import urlopen

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
PHOTOS = ROOT / "dataset" / "Reference"
BASE = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"


def download_model(url, destination):
    try:
        with urlopen(url, timeout=60) as source, destination.open("wb") as dest:
            copyfileobj(source, dest)
    except URLError as error:
        if sys.platform != "darwin" or not isinstance(
            error.reason, ssl.SSLCertVerificationError
        ):
            raise
        # The macOS curl uses the system trust store when Python lacks CA certificates.
        run(
            [
                "/usr/bin/curl", "--disable",
                "--fail", "--silent", "--show-error", "--location",
                "--proto", "=https",
                "--connect-timeout", "60",
                "--max-time", "300",
                "--output", str(destination),
                url,
            ],
            check=True,
        )


def model_file(relative, minimum):
    path = ROOT / "models" / Path(relative).name
    path.parent.mkdir(exist_ok=True)
    if not path.exists() or path.stat().st_size < minimum:
        print("Downloading", path.name, flush=True)
        try:
            with TemporaryDirectory(dir=path.parent) as directory:
                temp = Path(directory) / path.name
                download_model(BASE + relative, temp)
                if temp.stat().st_size < minimum:
                    raise OSError("Incomplete model download")
                temp.replace(path)
        except (OSError, CalledProcessError) as error:
            raise SystemExit(f"Could not download {path.name}: {error}") from None
    return str(path)


def extract(image, detector, recognizer):
    # YuNet locates the eyes, nose and mouth so SFace can align the crop.
    height, width = image.shape[:2]
    detector.setInputSize((width, height))
    _, faces = detector.detect(image)
    if faces is None or len(faces) != 1:
        return None
    aligned = recognizer.alignCrop(image, faces[0])
    vector = recognizer.feature(aligned).flatten()
    length = np.linalg.norm(vector)
    if vector.size != 128 or not np.isfinite(length) or length == 0:
        return None
    return vector / length


def main():
    files = sorted(PHOTOS.glob("face_*.jpg"))
    if not files:
        raise SystemExit("No face images found in " + str(PHOTOS))
    yunet = model_file("face_detection_yunet/face_detection_yunet_2023mar.onnx", 100000)
    sface = model_file("face_recognition_sface/face_recognition_sface_2021dec.onnx", 30000000)
    detector = cv2.FaceDetectorYN.create(yunet, "", (320, 320), 0.8)
    recognizer = cv2.FaceRecognizerSF.create(sface, "")
    vectors, names = [], []
    for path in files:
        image = cv2.imread(str(path))
        vector = None if image is None else extract(image, detector, recognizer)
        if vector is None:
            print("Skipped", path.name)
            continue
        vectors.append(vector)
        names.append(path.name)
    if not vectors:
        raise SystemExit("No usable faces. No new embeddings saved.")
    matrix = np.stack(vectors)
    output = PHOTOS / "embeddings.npz"
    np.savez(output, embeddings=matrix, filenames=names)
    print(f"Processed {len(names)}/{len(files)} photos. Shape: {matrix.shape}")
    print("First five numbers from", names[0], matrix[0, :5])
    print("Saved", output)


if __name__ == "__main__":
    main()
