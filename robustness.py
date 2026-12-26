"""
How far can the test score be trusted? Diagnostics only: nothing here tunes the classifier.

Run:  python robustness.py kinetics   (the backbone we use, fine-tuned on Kinetics-400 labels)
      python robustness.py selfsup    (same architecture, pretrained without any action labels)
"""
import sys

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from transformers import VideoMAEImageProcessor, VideoMAEModel

from video_classifier import DEVICE, MODEL_NAME, build_classifier, find_videos, read_frames

DATA = "dataset"
BACKBONES = {"kinetics": MODEL_NAME, "selfsup": "MCG-NJU/videomae-base"}
VARIANTS = {
    "normal": lambda f: f,
    "single middle frame": lambda f: [f[len(f) // 2]] * len(f),  # scene and pose, no motion
    "mirrored": lambda f: [x[:, ::-1].copy() for x in f],
    "darker (50%)": lambda f: [(x * 0.5).astype(np.uint8) for x in f],
    "first half only": lambda f: [f[i // 2] for i in range(len(f))],
}

name = sys.argv[1]
processor = VideoMAEImageProcessor.from_pretrained(BACKBONES[name])
model = VideoMAEModel.from_pretrained(BACKBONES[name]).to(DEVICE).eval()


@torch.no_grad()
def features(clips):
    out = []
    for frames in clips:
        inputs = processor(frames, return_tensors="pt").to(DEVICE)
        out.append(model(**inputs).last_hidden_state.mean(dim=1)[0].cpu().numpy())
    return np.stack(out)


train_paths, y_train = find_videos(DATA, "train")
test_paths, y_test = find_videos(DATA, "test")
train_clips = [read_frames(p) for p in train_paths]
test_clips = [read_frames(p) for p in test_paths]
X = {
    v: (features([f(c) for c in train_clips]), features([f(c) for c in test_clips]))
    for v, f in VARIANTS.items()
}


def cv_scores(X_all, y, seeds=10):
    return [
        (cross_val_predict(build_classifier(), X_all, y,
                           cv=StratifiedKFold(5, shuffle=True, random_state=s)) == y).sum()
        for s in range(seeds)
    ]


y_all = np.concatenate([y_train, y_test])
print(f"\n== {name} backbone ==")
for v in ("normal", "single middle frame"):
    scores = cv_scores(np.concatenate(X[v]), y_all)
    test = (build_classifier().fit(X[v][0], y_train).predict(X[v][1]) == y_test).sum()
    print(f"train and test on {v}: test {test}/12; "
          f"5-fold CV on all 40, 10 shuffles: mean {np.mean(scores):.1f}/40, "
          f"range {min(scores)}-{max(scores)}")
clf = build_classifier().fit(X["normal"][0], y_train)
for v in VARIANTS:
    print(f"train on normal, test on {v}: {(clf.predict(X[v][1]) == y_test).sum()}/12")
