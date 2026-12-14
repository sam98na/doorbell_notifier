"""Run the Blink door pipeline."""

import asyncio
import logging
import os
import sys

import yaml

from blink_downloader import (
    BlinkAuthError,
    close_blink,
    download_latest_clip,
    download_new_clips,
    open_blink,
)
from classifier.clip_classifier import ClipClassifier
from notifier import notify
from trigger_listener import listen_forever
from video_processor import extract_frames, save_thumbnail

LOGGER = logging.getLogger(__name__)


def load_config(path="config.yaml"):
    """Read config.yaml and apply environment overrides."""
    with open(path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    alert_topic = os.environ.get("NTFY_TOPIC_URL")
    trigger_topic = os.environ.get("NTFY_TRIGGER_TOPIC_URL")
    if alert_topic:
        config["ntfy"]["topic_url"] = alert_topic
    if trigger_topic:
        config["ntfy"]["trigger_topic_url"] = trigger_topic
    return config


class Pipeline:
    """One Blink session, one CLIP model, and one active run."""

    def __init__(self, config):
        self.config = config
        self.blink = None
        self.classifier = None
        self._gate = asyncio.Lock()
        self.running = False
        self.pending = False

    async def start(self):
        """Log in and load CLIP."""
        self.blink = await open_blink(self.config)
        classifier_config = self.config["classifier"]
        self.classifier = ClipClassifier(
            classifier_config["model"],
            classifier_config["pretrained"],
            float(classifier_config["confidence_threshold"]),
        )

    async def stop(self):
        """Close the Blink session."""
        if self.blink is not None:
            await close_blink(self.blink)

    async def accept_trigger(self, payload):
        """Wait for the clip, then run one pass. Ignore overlapping triggers."""
        async with self._gate:
            if self.running or self.pending:
                LOGGER.info("A run is already active. Ignore this trigger.")
                return
            self.pending = True
        try:
            wait_seconds = int(self.config["blink"]["clip_wait_seconds"])
            camera = payload.get("message", "")
            LOGGER.info("Trigger received for '%s'. Wait %s seconds.", camera, wait_seconds)
            await asyncio.sleep(wait_seconds)
            await self.process_new_clips(retry_if_empty=True)
        finally:
            async with self._gate:
                self.pending = False

    async def run_startup_test(self):
        """Download and classify the newest clip, ignoring the normal filters."""
        async with self._gate:
            self.running = True
        try:
            LOGGER.info("Startup test: download the latest clip.")
            clips = await download_latest_clip(self.blink, self.config)
            for clip in clips:
                await self._classify_and_notify(clip, startup_test=True)
        except BlinkAuthError:
            cooldown = int(self.config["blink"]["auth_cooldown_seconds"])
            LOGGER.exception(
                "Blink refused the session. Wait %s seconds before the next try.",
                cooldown,
            )
            await asyncio.sleep(cooldown)
        finally:
            async with self._gate:
                self.running = False

    async def process_new_clips(self, retry_if_empty=False):
        """Download unseen clips, classify them, and send alerts."""
        async with self._gate:
            if self.running:
                LOGGER.info("A run is already active. Skip this pass.")
                return
            self.running = True
        try:
            clips = await download_new_clips(
                self.blink, self.config, retry_if_empty=retry_if_empty
            )
            for clip in clips:
                await self._classify_and_notify(clip)
        except BlinkAuthError:
            cooldown = int(self.config["blink"]["auth_cooldown_seconds"])
            LOGGER.exception(
                "Blink refused the session. Wait %s seconds before the next try.",
                cooldown,
            )
            await asyncio.sleep(cooldown)
        finally:
            async with self._gate:
                self.running = False

    async def _classify_and_notify(self, clip, startup_test=False):
        fps = int(self.config["classifier"]["sample_fps"])
        frames = extract_frames(clip.path, fps=fps)
        thumb_path = os.path.splitext(clip.path)[0] + ".jpg"
        if not save_thumbnail(frames, thumb_path):
            LOGGER.error("Clip %s has no thumbnail.", clip.clip_id)
            return
        result = self.classifier.classify_frames(frames)
        LOGGER.info(
            "Clip %s is %s at %.2f.",
            clip.clip_id,
            result["bucket"],
            result["confidence"],
        )
        notify_on = set(self.config["ntfy"].get("notify_on", []))
        if result["bucket"] not in notify_on and not startup_test:
            return
        description = result["description"]
        if startup_test:
            description = f"Startup test: {description}"
        notify(
            self.config["ntfy"]["topic_url"],
            result["bucket"],
            description,
            result["confidence"],
            thumb_path,
        )


async def async_main():
    """Start the trigger listener."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    pipeline = Pipeline(load_config())
    await pipeline.start()
    await pipeline.run_startup_test()
    listener = asyncio.create_task(
        listen_forever(
            pipeline.config["ntfy"]["trigger_topic_url"],
            pipeline.accept_trigger,
        )
    )
    try:
        await listener
    finally:
        listener.cancel()
        await pipeline.stop()


def main():
    """Command entry point."""
    try:
        asyncio.run(async_main())
    except KeyboardInterrupt:
        sys.exit(0)


if __name__ == "__main__":
    main()
