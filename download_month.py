"""Download the last month of Sync Module clips for eval.py."""

import argparse
import asyncio
import logging
import sys

from blink_downloader import BlinkAuthError, close_blink, download_recent_days, open_blink
from main import load_config

LOGGER = logging.getLogger(__name__)


async def _run(days, output, config_path):
    config = load_config(config_path)
    blink = await open_blink(config)
    try:
        clips = await download_recent_days(blink, config, days, output)
    finally:
        await close_blink(blink)
    print(f"Saved {len(clips)} clip(s) in {output}.")
    print("Move each file into the folder for its true bucket, such as PERSON_GOING_IN.")
    print(f"Then run: python eval.py --clips {output}")
    return 0


def main():
    """Command entry point."""
    parser = argparse.ArgumentParser(
        description="Download Sync Module clips from the last month."
    )
    parser.add_argument(
        "--days",
        type=int,
        default=30,
        help="How many days back to download. The default is 30.",
    )
    parser.add_argument(
        "--output",
        default="eval_clips",
        help="Folder for the MP4 files. The default is eval_clips.",
    )
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    try:
        return asyncio.run(_run(args.days, args.output, args.config))
    except BlinkAuthError as exc:
        LOGGER.error("%s", exc)
        return 1
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
