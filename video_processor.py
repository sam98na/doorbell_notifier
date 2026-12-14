"""Sample frames from a door clip."""

import cv2
from PIL import Image

_MAX_CONSECUTIVE_FAILURES = 12


def _video_seconds(frame_count, video_fps):
    """Return the whole-second length reported by the file."""
    if frame_count <= 0 or video_fps <= 0:
        return 0
    return max(1, int(round(frame_count / video_fps)))


def _make_slots(total_seconds, frames_per_second):
    """Build one slot for each frame of each second. The first part is the first 25%."""
    split_at = total_seconds * 0.25
    span = 1 / frames_per_second
    slots = []
    for second in range(1, total_seconds + 1):
        for frame_index in range(1, frames_per_second + 1):
            start = (second - 1) + (frame_index - 1) * span
            slots.append(
                {
                    "name": f"second{second}frame{frame_index}",
                    "second": second,
                    "index": frame_index,
                    "half": 1 if start < split_at else 2,
                    "start": start,
                    "center": start + (span / 2),
                    "image": None,
                    "distance": None,
                }
            )
    return slots


def _place_frame(slots, timestamp, image, total_seconds, frames_per_second):
    """Keep the picture closest to the center of its time slot."""
    if timestamp >= total_seconds:
        slot = slots[-1]
    else:
        second = int(timestamp) + 1
        offset = timestamp - (second - 1)
        frame_index = min(frames_per_second, int(offset * frames_per_second) + 1)
        slot = slots[(second - 1) * frames_per_second + (frame_index - 1)]
    distance = abs(timestamp - slot["center"])
    if slot["image"] is None or distance < slot["distance"]:
        slot["image"] = image
        slot["distance"] = distance


def extract_frames(path, fps=2):
    """Return one slot per frame of each second. A bad packet leaves the slot empty."""
    frames_per_second = max(1, int(fps))
    capture = cv2.VideoCapture(path)
    video_fps = capture.get(cv2.CAP_PROP_FPS) or 15
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    total_seconds = _video_seconds(frame_count, video_fps)
    if not total_seconds:
        capture.release()
        return []
    slots = _make_slots(total_seconds, frames_per_second)
    index = 0
    consecutive_failures = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            consecutive_failures += 1
            index += 1
            if index >= frame_count or consecutive_failures >= _MAX_CONSECUTIVE_FAILURES:
                break
            continue
        consecutive_failures = 0
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        _place_frame(
            slots,
            index / video_fps,
            Image.fromarray(rgb),
            total_seconds,
            frames_per_second,
        )
        index += 1
        if index >= frame_count:
            break
    capture.release()
    for slot in slots:
        slot.pop("start", None)
        slot.pop("center", None)
        slot.pop("distance", None)
    return slots


def save_thumbnail(frames, path):
    """Save the middle real frame as a JPEG thumbnail."""
    images = []
    for slot in frames:
        image = slot.get("image") if isinstance(slot, dict) else slot
        if image is not None:
            images.append(image)
    if not images:
        return None
    middle = images[len(images) // 2]
    middle.save(path, format="JPEG", quality=80)
    return path
