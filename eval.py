"""Score CLIP buckets against labeled clips."""

import argparse
import os
import sys

from classifier.clip_classifier import ClipClassifier, outcome_labels
from main import load_config
from video_processor import extract_frames


def ensure_bucket_folders(folder):
    """Create one empty folder for each score label."""
    os.makedirs(folder, exist_ok=True)
    for bucket in outcome_labels():
        os.makedirs(os.path.join(folder, bucket), exist_ok=True)


def _label_for(file_name):
    bucket = file_name.split("__", 1)[0]
    if bucket in outcome_labels():
        return bucket
    return None


def _clip_paths(folder):
    found = []
    skipped = 0
    labels = set(outcome_labels())
    if not os.path.isdir(folder):
        return found, skipped
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if os.path.isdir(path):
            if name not in labels:
                continue
            for file_name in sorted(os.listdir(path)):
                if file_name.lower().endswith(".mp4"):
                    found.append((os.path.join(path, file_name), name))
            continue
        if not name.lower().endswith(".mp4"):
            continue
        label = _label_for(name)
        if label is None:
            skipped += 1
            continue
        found.append((path, label))
    return found, skipped


def _print_half(name, buckets):
    print(f"  {name}:")
    for item in buckets:
        score = item.get("confidence")
        if score is None:
            print(f"    {item['name']}: {item['bucket']}")
        else:
            print(f"    {item['name']}: {item['bucket']} {score:.2f}")


def _print_bucket(bucket, counts):
    count = sum(counts.values())
    hits = counts.get(bucket, 0)
    print(bucket)
    if count == 0:
        print("  clips 0")
        print("")
        return 0, 0
    print(f"  clips {count}")
    print(f"  correct {hits}/{count} {hits / count:.2f}")
    for predicted in sorted(counts):
        print(f"  predicted {predicted} {counts[predicted]}")
    print("")
    return hits, count


def _testing_dir(folder):
    if os.path.basename(os.path.normpath(folder)) == "testing":
        return folder
    return os.path.join(folder, "testing")


def _testing_clips(folder):
    testing_dir = _testing_dir(folder)
    found = []
    if not os.path.isdir(testing_dir):
        return found
    for file_name in sorted(os.listdir(testing_dir)):
        path = os.path.join(testing_dir, file_name)
        if os.path.isfile(path) and file_name.lower().endswith(".mp4"):
            found.append((path, _label_for(file_name)))
    return found


def evaluate(folder, config, testing=False):
    """Print one accuracy summary for each bucket."""
    if testing:
        clips = _testing_clips(folder)
        skipped = 0
    else:
        ensure_bucket_folders(folder)
        clips, skipped = _clip_paths(folder)
    if not clips:
        if testing:
            print("No clips found in testing.")
        else:
            print("No labeled clips found.")
        return 1
    classifier_config = config["classifier"]
    classifier = ClipClassifier(
        classifier_config["model"],
        classifier_config["pretrained"],
        float(classifier_config["confidence_threshold"]),
    )
    fps = int(classifier_config["sample_fps"])
    labels = outcome_labels()
    predicted = {bucket: {} for bucket in labels}
    labeled_count = 0
    for path, expected in clips:
        frames = extract_frames(path, fps=fps)
        result = classifier.classify_frames(frames)
        if testing:
            video_name = os.path.basename(path)
            print(
                f"{video_name}: firsthalf: {result['first_half']}, "
                f"secondhalf: {result['second_half']}, "
                f"final: {result['bucket']} {result['confidence']:.2f}"
            )
            _print_half("half1", result["first_frames"])
            _print_half("half2", result["second_frames"])
        if expected is None:
            continue
        labeled_count += 1
        got = result["bucket"]
        predicted[expected][got] = predicted[expected].get(got, 0) + 1
    if testing and labeled_count == 0:
        return 0
    total_count = 0
    correct_count = 0
    for bucket in labels:
        hits, count = _print_bucket(bucket, predicted[bucket])
        total_count += count
        correct_count += hits
    if total_count:
        print(f"overall {correct_count}/{total_count} {correct_count / total_count:.2f}")
    if skipped:
        print(f"skipped {skipped} clip(s) outside a bucket folder")
    return 0


def main():
    """Command entry point."""
    parser = argparse.ArgumentParser(description="Score labeled door clips.")
    parser.add_argument("--clips", required=True, help="Folder of labeled MP4 files.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--testing",
        action="store_true",
        help="Score only MP4 files in the testing folder and print each half.",
    )
    args = parser.parse_args()
    return evaluate(args.clips, load_config(args.config), testing=args.testing)


if __name__ == "__main__":
    sys.exit(main())
