# Results: action recognition from 40 videos

The classifier got all 12 test videos right, and all 28 training videos right in cross-validation. I wouldn't call it a 100% accurate model, though. With only 12 test videos, the 95% confidence interval for the true accuracy runs from about 74% to 100%.

## How it works

I take 16 evenly spaced frames from the video and pass them through VideoMAE-Base, a pretrained video model. That gives 768 numbers describing the clip, and a logistic regression turns those into one of the four labels.

Seven training videos per class isn't enough to train a video network, and fine-tuning one would be risky too. So I left VideoMAE frozen and only trained the small classifier on top.

I chose a video model over an image model because a single frame can be ambiguous. Someone standing upright could be about to squat or about to lunge, and you only find out when they move.

With 768 features and 28 training videos, the main danger is overfitting, so the logistic regression is strongly regularised. I picked that setting up front and didn't tune it. Training only reads the `train/` folders, and the saved model is the same one I tested.

## Running it

```
python video_classifier.py train    dataset
python video_classifier.py evaluate dataset
python video_classifier.py predict  new_video.mp4
```

The extra checks below come from `python robustness.py kinetics` and `python robustness.py selfsup`.

## Why is the score so high?

Mostly because the pretrained model had a head start. It was fine-tuned on Kinetics-400, which already has labels for squat, lunge and skipping rope. Of our four actions, only jumping jacks is new to it.

To see how much that helped, I tried the same setup with a version of VideoMAE that was never given action labels. I also tried the final model with one frame repeated 16 times, so there was no motion to learn from.

| Setup | Test videos | Cross-validation on all 40 (average of 10 runs) |
|---|---|---|
| Final model | 12/12 | 39.8/40 |
| VideoMAE without action labels | 8/12 | 22.1/40 |
| One repeated frame, no motion | 10/12 | 24.7/40 |

Both versions do much worse. The single frame still beats guessing, which would get about 10 out of 40, so the pose or background gives something away. But the model clearly needs the movement to do well.

I also tried altering the test clips. The final model still got 12/12 when they were mirrored or darkened by half, and 11/12 when it only saw the first half of each clip.

## Where I'd be careful

- It always picks one of the four actions. Show it a push-up and it will still answer with one of them.
- Lunges and squats are the easiest to mix up. Its shakiest correct answer was a lunge at 44%, with squat next at 27%.
- Every clip here is a trimmed 3-second video. I haven't tried long, untrimmed or oddly filmed ones.
- UCF101 and Kinetics both come from YouTube, so the pretrained model may have seen some of these videos before. I haven't been able to rule that out.
- The percentages are useful for ranking the labels, but I wouldn't read 80% as "right 80% of the time".

## What I'd do next

First, I'd film some new clips and test on those, since that would answer most of the doubts above. After that, I'd add an "other" class and have it look at several sections of longer videos instead of one set of 16 frames.
