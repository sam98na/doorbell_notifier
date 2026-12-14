"""Send a CLIP result to the ntfy alert topic."""

import logging

import requests

LOGGER = logging.getLogger(__name__)

_HIGH_BUCKETS = {"PERSON_AT_DOOR", "PERSON_GOING_IN", "PERSON_GOING_OUT"}
_TAGS = {
    "PERSON_AT_DOOR": "door,person",
    "PERSON_GOING_IN": "door,arrow_right",
    "PERSON_GOING_OUT": "door,arrow_left",
    "PACKAGE_DELIVERY": "package",
    "PACKAGE_PICKUP": "package",
    "INTERNAL_VIEW": "house",
    "NO_ACTIVITY": "bell",
    "PERSON_ACROSS_THE_WAY": "door,person",
    "NEIGHBOR_ENTERING": "arrow_right",
    "NEIGHBOR_EXITING": "arrow_left",
    "PERSON_LEAVING_AREA": "arrow_down",
    "UNCERTAIN": "bell",
}


def priority_for(bucket):
    """Return the ntfy priority for a bucket."""
    if bucket in _HIGH_BUCKETS:
        return "high"
    return "default"


def tags_for(bucket):
    """Return ntfy tags for a bucket."""
    return _TAGS.get(bucket, "bell")


def notify(topic_url, bucket, description, confidence, thumbnail_path):
    """Upload the thumbnail and the bucket text in one PUT."""
    message = f"{description} ({confidence:.2f})"
    with open(thumbnail_path, "rb") as handle:
        response = requests.put(
            topic_url,
            data=handle,
            headers={
                "Filename": "doorbell.jpg",
                "Title": bucket,
                "Message": message,
                "Priority": priority_for(bucket),
                "Tags": tags_for(bucket),
            },
            timeout=30,
        )
    response.raise_for_status()
    LOGGER.info("Sent %s to the alert topic.", bucket)
    return response
