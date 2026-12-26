# Action recognition from 40 videos

Takes a short exercise video and predicts jumping jack, jump rope, lunge or squat. It uses a frozen, pretrained VideoMAE model with a small logistic regression on top, and got 12/12 test videos right.

[RESULTS.md](RESULTS.md) explains the approach, the results and how far to trust them.

## Setup

```
python -m venv .venv
source .venv/bin/activate
pip install torch torchvision transformers "scikit-learn>=1.10" opencv-python joblib
```

The pretrained model downloads the first time you run it.

## Predict a new video

The trained classifier is included, so this works straight away:

```
python video_classifier.py predict new_video.mp4
```

## Reproduce the results

The videos aren't included here. Copy the `dataset/` folder from the [challenge repository](https://github.com/ai2see/action-recognition-challenge) into this one, then run:

```
python video_classifier.py train dataset
python video_classifier.py evaluate dataset
python robustness.py kinetics
python robustness.py selfsup
```
