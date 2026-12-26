"""
Input video -> VideoMAE-Base (frozen) -> 768 features -> Logistic Regression -> label

Folder layout (class folder name = label):
    dataset/
        squat/  train/ a.mp4 ...   test/ b.mp4 ...
        lunge/  train/ ...         test/ ...

Install:   pip install torch torchvision transformers "scikit-learn>=1.10" opencv-python joblib
Train:     python video_classifier.py train dataset
Evaluate:  python video_classifier.py evaluate dataset
Predict:   python video_classifier.py predict new_video.mp4

train only ever reads the train/ folders; evaluate only reads the test/ folders.
"""
import argparse
from pathlib import Path

import cv2
import joblib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import VideoMAEImageProcessor, VideoMAEModel

MODEL_NAME = "MCG-NJU/videomae-base-finetuned-kinetics"
NUM_FRAMES = 16
EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
DEVICE = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)


# 1. Input video -> 16 evenly spaced RGB frames
def read_frames(path):
    # Count by decoding: the frame count stored in the file is often wrong.
    cap = cv2.VideoCapture(str(path))
    total = 0
    while cap.grab():
        total += 1
    cap.release()
    if total == 0:
        raise ValueError(f"Could not read any frames from {path}")

    wanted = np.linspace(0, total - 1, NUM_FRAMES).round().astype(int)
    needed, frames = set(wanted.tolist()), {}
    cap = cv2.VideoCapture(str(path))
    for i in range(total):
        if not cap.grab():
            break
        if i in needed:
            ok, frame = cap.retrieve()
            if ok:
                frames[i] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    cap.release()
    if any(i not in frames for i in needed):
        raise ValueError(f"Could not decode all sampled frames from {path}")
    return [frames[i] for i in wanted]  # repeats frames if the video has < 16


# 2. Frames -> 768 features
class FeatureExtractor:
    def __init__(self):
        self.processor = VideoMAEImageProcessor.from_pretrained(MODEL_NAME)
        self.model = VideoMAEModel.from_pretrained(MODEL_NAME).to(DEVICE).eval()

    @torch.no_grad()
    def __call__(self, path):
        inputs = self.processor(read_frames(path), return_tensors="pt").to(DEVICE)
        tokens = self.model(**inputs).last_hidden_state  # (1, 1568, 768)
        return tokens.mean(dim=1).squeeze(0).cpu().numpy()  # (768,)


# 3. Features -> label
def build_classifier():
    # Large alpha = strong regularisation, needed with 768 features and few videos.
    # (alpha=100 is the same as C=0.01 in scikit-learn before 1.10.)
    return make_pipeline(StandardScaler(), LogisticRegression(alpha=100, max_iter=2000))


def find_videos(data_dir, split):
    paths = sorted(
        p for p in Path(data_dir).glob(f"*/{split}/*") if p.suffix.lower() in EXTENSIONS
    )
    if not paths:
        raise SystemExit(f"No videos found in {data_dir}/<class>/{split}/")
    return paths, np.array([p.parent.parent.name for p in paths])


def extract_all(paths):
    extract = FeatureExtractor()
    features = []
    for i, path in enumerate(paths, 1):
        print(f"[{i}/{len(paths)}] {path}")
        features.append(extract(path))
    return np.stack(features)


def report(labels, predicted, classes):
    print(f"Correct: {(labels == predicted).sum()}/{len(labels)}")
    print(classification_report(labels, predicted, labels=classes, zero_division=0))
    print("Confusion matrix (rows = true, columns = predicted):", list(classes))
    print(confusion_matrix(labels, predicted, labels=classes))


def train(data_dir, model_out):
    paths, labels = find_videos(data_dir, "train")
    classes, counts = np.unique(labels, return_counts=True)
    print("Training videos per class:", dict(zip(classes.tolist(), counts.tolist())))
    if len(classes) < 2 or counts.min() < 2:
        raise SystemExit("Need at least 2 class folders with at least 2 training videos each.")
    X = extract_all(paths)

    # Every video is predicted by a model that did not see it in training.
    folds = StratifiedKFold(min(5, int(counts.min())), shuffle=True, random_state=42)
    predicted = cross_val_predict(build_classifier(), X, labels, cv=folds)
    print("\nCross-validation on the training videos")
    report(labels, predicted, classes.tolist())

    joblib.dump(build_classifier().fit(X, labels), model_out)
    print(f"\nSaved classifier to {model_out}")


def evaluate(data_dir, model_path):
    classifier = joblib.load(model_path)
    paths, labels = find_videos(data_dir, "test")
    probs = classifier.predict_proba(extract_all(paths))
    predicted = classifier.classes_[probs.argmax(axis=1)]
    print("\nHeld-out test videos")
    for path, label, guess, p in zip(paths, labels, predicted, probs.max(axis=1)):
        print(f"  {'ok   ' if label == guess else 'WRONG'} {path.name}: {guess} ({p:.1%})")
    report(labels, predicted, classifier.classes_.tolist())


def predict(video, model_path):
    classifier = joblib.load(model_path)
    probs = classifier.predict_proba(FeatureExtractor()(video).reshape(1, -1))[0]
    order = probs.argsort()[::-1]
    print(f"Final output: {classifier.classes_[order[0]]}")
    for i in order:
        print(f"  {classifier.classes_[i]}: {probs[i]:.1%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("data_dir")
    t.add_argument("--model", default="classifier.joblib")
    e = sub.add_parser("evaluate")
    e.add_argument("data_dir")
    e.add_argument("--model", default="classifier.joblib")
    p = sub.add_parser("predict")
    p.add_argument("video")
    p.add_argument("--model", default="classifier.joblib")
    args = parser.parse_args()
    if args.command == "train":
        train(args.data_dir, args.model)
    elif args.command == "evaluate":
        evaluate(args.data_dir, args.model)
    else:
        predict(args.video, args.model)
