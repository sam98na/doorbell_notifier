"""CLIP zero-shot buckets for door clips."""

import logging
import os

import open_clip
import torch

from classifier.sequence_rules import FINAL_RESULTS, SEQUENCE_RULES

LOGGER = logging.getLogger(__name__)

BUCKETS = {
    "PERSON_AT_DOOR": "a person standing near the middle of frame not moving too much",
    "PERSON_ACROSS_THE_WAY": "a small person figure far away from camera at the two doors in frame",
    "NEIGHBOR": "a person primarily in the right side of the frame, specifically not in the middle of the frame",
    "PERSON_WALKING_DOWN_STAIRS": "a person walking down the stairs to the left of frame, facing left", 
    "PERSON_WALKING_UP_STAIRS": "a person walking up the stairs to the left of frame, facing right",
    "INTERNAL_VIEW": "a person inside an apartment",
    "NO_ACTIVITY": "no activity in frame"
}

_OPEN_CLIP_NAMES = {
    "ViT-B/32": "ViT-B-32",
    "ViT-B-32": "ViT-B-32",
}

_OPENAI_CACHE_REPO = "models--timm--vit_base_patch32_clip_224.openai"
_OPENAI_WEIGHT_NAMES = ("open_clip_model.safetensors", "open_clip_pytorch_model.bin")


def outcome_labels():
    """Return CLIP buckets, then final names that are not buckets."""
    labels = list(BUCKETS)
    seen = set(labels)
    for name in list(SEQUENCE_RULES.values()) + list(FINAL_RESULTS):
        if name and name not in seen:
            labels.append(name)
            seen.add(name)
    return labels


def _description(bucket):
    """Return the alert sentence for a bucket or a sequence result."""
    if bucket in BUCKETS:
        return BUCKETS[bucket]
    if bucket in FINAL_RESULTS:
        return FINAL_RESULTS[bucket]
    if bucket == "UNCERTAIN":
        return "the clip does not match a known scene"
    return bucket.replace("_", " ").lower()


def _final_result(first_label, second_label, first_confidence, second_confidence):
    """Resolve the clip from a sequence rule, or from two matching half buckets."""
    resolved = SEQUENCE_RULES.get((first_label, second_label))
    confidence = max(first_confidence, second_confidence)
    if resolved:
        bucket = resolved
    elif first_label == second_label and first_label in BUCKETS:
        bucket = first_label
    else:
        bucket = "UNCERTAIN"
    return bucket, _description(bucket), round(confidence, 4)


def _validate_sequence_rules():
    """Fail fast when a half name is not a CLIP bucket."""
    for pair, resolved in SEQUENCE_RULES.items():
        if len(pair) != 2:
            raise ValueError("Each sequence rule needs a first half and a second half.")
        for name in pair:
            if name not in BUCKETS:
                raise ValueError(f"A half must be a CLIP bucket: {name}")
        if not isinstance(resolved, str):
            raise ValueError("A sequence rule result must be text.")
        if resolved in ("UNCERTAIN", "empty"):
            raise ValueError(f"A sequence rule cannot resolve to {resolved}.")


def _majority_bucket(labels, half_probabilities):
    """Pick the bucket that wins the most frames. A tie uses the higher mean score."""
    frame_indexes = [int(row.argmax()) for row in half_probabilities]
    frame_buckets = [labels[index] for index in frame_indexes]
    counts = {}
    for index in frame_indexes:
        counts[index] = counts.get(index, 0) + 1
    top_count = max(counts.values())
    tied = [index for index, count in counts.items() if count == top_count]
    mean = half_probabilities.mean(dim=0)
    winner = max(tied, key=lambda index: float(mean[index]))
    return labels[winner], frame_buckets, float(mean[winner])


def _cached_openai_weights():
    """Return the local OpenAI CLIP file when the cache already has it."""
    hub = os.environ.get("HUGGINGFACE_HUB_CACHE") or os.environ.get("HF_HUB_CACHE")
    if not hub:
        hub = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")
    snapshots = os.path.join(hub, _OPENAI_CACHE_REPO, "snapshots")
    if not os.path.isdir(snapshots):
        return None
    found = []
    for root, _dirs, files in os.walk(snapshots):
        for name in files:
            if name in _OPENAI_WEIGHT_NAMES:
                found.append(os.path.join(root, name))
    if not found:
        return None
    found.sort(key=lambda path: (path.endswith(".bin"), -os.path.getmtime(path)))
    return found[0]


class ClipClassifier:
    """Score frames against the bucket prompts."""

    def __init__(self, model_name, pretrained, threshold):
        _validate_sequence_rules()
        clip_name = _OPEN_CLIP_NAMES.get(model_name, model_name)
        weight_source = pretrained
        if pretrained == "openai":
            cached = _cached_openai_weights()
            if cached:
                weight_source = cached
                LOGGER.info("CLIP weights loaded from local cache.")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            clip_name,
            pretrained=weight_source,
            force_quick_gelu=(pretrained == "openai"),
        )
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(clip_name)
        self.labels = list(BUCKETS)
        self.threshold = threshold
        tokens = self.tokenizer([BUCKETS[label] for label in self.labels])
        with torch.no_grad():
            text_features = self.model.encode_text(tokens)
            self.text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        LOGGER.info("CLIP %s is ready.", clip_name)

    def classify_frames(self, frames):
        """Return the bucket, prompt text, and confidence for one clip."""
        if not frames:
            return {
                "bucket": "UNCERTAIN",
                "description": "the clip has no frames",
                "confidence": 0.0,
                "first_half": "UNCERTAIN",
                "second_half": "UNCERTAIN",
                "first_frames": [],
                "second_frames": [],
            }
        scored = []
        for slot in frames:
            image = slot.get("image")
            if image is None:
                scored.append({"name": slot["name"], "half": slot["half"], "bucket": "empty", "probs": None})
                continue
            probs = self._frame_probability(image)
            scored.append(
                {
                    "name": slot["name"],
                    "half": slot["half"],
                    "bucket": self.labels[int(probs.argmax())],
                    "probs": probs,
                }
            )
        first_label, first_frames, first_confidence = self._half_majority(scored, 1)
        second_label, second_frames, second_confidence = self._half_majority(scored, 2)
        real = [slot["probs"] for slot in scored if slot["probs"] is not None]
        if not real:
            return {
                "bucket": "UNCERTAIN",
                "description": "the clip has no frames",
                "confidence": 0.0,
                "first_half": first_label,
                "second_half": second_label,
                "first_frames": first_frames,
                "second_frames": second_frames,
            }
        bucket, description, confidence = _final_result(
            first_label,
            second_label,
            first_confidence,
            second_confidence,
        )
        return {
            "bucket": bucket,
            "description": description,
            "confidence": round(confidence, 4),
            "first_half": first_label,
            "second_half": second_label,
            "first_frames": first_frames,
            "second_frames": second_frames,
        }

    def _half_majority(self, scored, half):
        """Return the majority bucket for one half. An empty slot does not vote."""
        items = [slot for slot in scored if slot["half"] == half]
        display = []
        for slot in items:
            if slot["probs"] is None:
                score = None
            else:
                score = round(float(slot["probs"].max()), 4)
            display.append({"name": slot["name"], "bucket": slot["bucket"], "confidence": score})
        real = [slot for slot in items if slot["probs"] is not None]
        if not real:
            return "UNCERTAIN", display, 0.0
        stacked = torch.stack([slot["probs"] for slot in real])
        label, _frame_buckets, confidence = _majority_bucket(self.labels, stacked)
        return label, display, confidence

    def _frame_probability(self, frame):
        image = self.preprocess(frame).unsqueeze(0)
        with torch.no_grad():
            image_features = self.model.encode_image(image)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            logits = 100.0 * image_features @ self.text_features.T
            return logits.softmax(dim=-1).squeeze(0)
