# Face Recognition System

A local, single-person webcam demo. YuNet detects faces and SFace produces 128-dimensional embeddings. The app normalizes the average enrollment vector and compares it with a new sample using cosine similarity. Scores are similarities, not probabilities.

## Run with Python 3.11+
```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest
python capture.py
python extract.py
python recognize.py
```

Allow camera access. With only your own face in view press Space to collect up to 50 crops. Q exits the camera. Extraction downloads the two ONNX models from OpenCV Zoo on first use. For one comparison at a time use `python match.py` and press Space.

Photos and embeddings stay under dataset/Reference. Delete that directory to erase enrollment before changing users. Never commit it. The 0.50 cutoff is illustrative and sensitive to lighting and pose. There is no liveness check. Do not use for access control.
