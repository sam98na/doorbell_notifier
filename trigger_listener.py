"""Listen for Blink start messages on an ntfy topic."""

import asyncio
import json
import logging

import aiohttp

LOGGER = logging.getLogger(__name__)


async def listen_forever(topic_url, on_message):
    """Read the ntfy JSON stream and call on_message for each message."""
    stream_url = topic_url.rstrip("/") + "/json"
    timeout = aiohttp.ClientTimeout(total=None, sock_connect=30, sock_read=None)
    while True:
        try:
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.get(stream_url) as response:
                    response.raise_for_status()
                    LOGGER.info("Listening on %s.", stream_url)
                    while True:
                        raw = await response.content.readline()
                        if not raw:
                            break
                        line = raw.strip()
                        if not line:
                            continue
                        payload = json.loads(line)
                        if payload.get("event") != "message":
                            continue
                        asyncio.create_task(_safe_call(on_message, payload))
        except asyncio.CancelledError:
            raise
        except Exception:
            LOGGER.exception("The trigger stream stopped. Connect again in 5 seconds.")
            await asyncio.sleep(5)


async def _safe_call(on_message, payload):
    try:
        await on_message(payload)
    except Exception:
        LOGGER.exception("The trigger handler failed.")
