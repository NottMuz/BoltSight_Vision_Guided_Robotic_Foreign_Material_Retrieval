"""Train a binary linear SVM on BoltSight HOG features."""

import argparse
from pathlib import Path

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path, help="Path to hog_features.npz")
    args = parser.parse_args()

    with np.load(args.features) as data:
        features = data["X"].astype(np.float32)
        labels = data["label"]
        splits = data["split"]

    if set(np.unique(labels)) != {"screw_or_bolt", "other"}:
        raise ValueError(f"Unexpected class labels: {np.unique(labels)}")

    # OpenCV expects integer class labels. Use 1 for a screw/bolt and 0 for other.
    targets = (labels == "screw_or_bolt").astype(np.int32)
    train = splits == "train"
    val = splits == "val"

    for name, subset in [("train", train), ("val", val)]:
        if len(np.unique(targets[subset])) != 2:
            raise ValueError(f"The {name} split needs examples of both classes.")

    svm = cv2.ml.SVM_create()
    svm.setType(cv2.ml.SVM_C_SVC)
    svm.setKernel(cv2.ml.SVM_LINEAR)
    svm.setC(1.0)

    svm.train(features[train], cv2.ml.ROW_SAMPLE, targets[train])

    model_path = Path(__file__).resolve().parent / "models" / "bolt_hog_svm.xml"
    model_path.parent.mkdir(exist_ok=True)
    svm.save(str(model_path))

    # Validate using the saved model, just as run.py will load it later.
    saved_svm = cv2.ml.SVM_load(str(model_path))
    _, predictions = saved_svm.predict(features[val])
    predicted = predictions.ravel().astype(np.int32)
    actual = targets[val]

    tp = int(np.sum((actual == 1) & (predicted == 1)))
    fn = int(np.sum((actual == 1) & (predicted == 0)))
    fp = int(np.sum((actual == 0) & (predicted == 1)))
    tn = int(np.sum((actual == 0) & (predicted == 0)))

    print(f"Model saved to {model_path}")
    print(f"Trained on {train.sum()} crops | Validated on {val.sum()} crops")
    print()
    print("Validation results          Predicted bolt    Predicted other")
    print(f"Actual screw_or_bolt        {tp:14d}    {fn:15d}")
    print(f"Actual other                {fp:14d}    {tn:15d}")
    print()
    if tp + fp:
        print(f"Bolt precision: {tp / (tp + fp):.1%}")
    else:
        print("Bolt precision: undefined (no crops predicted as bolts)")
    print(f"Bolt recall:    {tp / (tp + fn):.1%}")


if __name__ == "__main__":
    main()