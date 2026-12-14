"""Download new Blink Sync Module clips."""

import asyncio
import datetime
import json
import logging
import os
import sys
from dataclasses import dataclass

import aiohttp
from aiohttp import ClientSession
from blinkpy.auth import Auth, BlinkTwoFARequiredError, LoginError, TokenRefreshFailed
from blinkpy.blinkpy import Blink
from blinkpy.helpers.util import json_load

LOGGER = logging.getLogger(__name__)


class BlinkAuthError(Exception):
    """Blink refused the session. The caller must wait before it tries again."""

    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


@dataclass
class SavedClip:
    """One clip saved on disk."""

    clip_id: str
    path: str
    camera_name: str
    created_at: str


def restrict_file(path):
    """Limit a credentials file to the current user."""
    if os.name == "nt":
        user = os.environ.get("USERNAME", "")
        if user:
            os.system(
                f'icacls "{path}" /inheritance:r /grant:r "{user}:(R,W)" >NUL 2>&1'
            )
        return
    os.chmod(path, 0o600)


def load_state(path):
    """Read processed clip ids."""
    if not os.path.exists(path):
        return set()
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    return set(str(item) for item in data.get("processed_ids", []))


def save_state(path, processed_ids):
    """Write processed clip ids."""
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"processed_ids": sorted(processed_ids)}, handle, indent=2)
    restrict_file(path)


def _is_recent(created_at, max_age_seconds):
    """Return True when the clip timestamp is inside the age window."""
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=datetime.timezone.utc)
    now = datetime.datetime.now(datetime.timezone.utc)
    age = now - created_at.astimezone(datetime.timezone.utc)
    return age.total_seconds() <= max_age_seconds


def _pending_clips(manifest, processed, max_age_seconds):
    """Keep clips that are unseen and inside the age window."""
    pending = []
    for item in manifest:
        if str(item.id) in processed:
            continue
        if not _is_recent(item.created_at, max_age_seconds):
            continue
        pending.append(item)
    return pending


def _safe_part(value):
    cleaned = []
    for char in str(value):
        if char.isalnum() or char in "-_":
            cleaned.append(char)
        else:
            cleaned.append("_")
    text = "".join(cleaned).strip("_")
    return text or "clip"


def _auth_status(exc):
    if isinstance(exc, aiohttp.ClientResponseError):
        return exc.status
    text = str(exc)
    if "401" in text:
        return 401
    if "403" in text:
        return 403
    return None


async def open_blink(config):
    """Log in and save the session token."""
    blink_config = config["blink"]
    creds_file = blink_config["creds_file"]
    session = ClientSession()
    blink = Blink(session=session)
    try:
        if os.path.exists(creds_file):
            login_data = await json_load(creds_file)
        else:
            username = os.environ.get("BLINK_USERNAME", "")
            password = os.environ.get("BLINK_PASSWORD", "")
            if not username or not password:
                raise BlinkAuthError(
                    "Set BLINK_USERNAME and BLINK_PASSWORD for the first login."
                )
            login_data = {"username": username, "password": password}
        blink.auth = Auth(login_data, no_prompt=True, session=session)
        try:
            started = await blink.start()
        except BlinkTwoFARequiredError:
            pin = os.environ.get("BLINK_2FA_PIN", "").strip()
            if not pin and sys.stdin.isatty():
                pin = input("Blink 2FA pin: ").strip()
            if not pin:
                raise BlinkAuthError("Set BLINK_2FA_PIN and start the pipeline again.")
            started = await blink.send_2fa_code(pin)
        if not started or not blink.available:
            raise BlinkAuthError("Blink login failed.", status=401)
        await blink.save(creds_file)
        restrict_file(creds_file)
        return blink
    except (LoginError, TokenRefreshFailed) as exc:
        await session.close()
        raise BlinkAuthError(str(exc), status=401) from exc
    except BlinkAuthError:
        await session.close()
        raise
    except Exception as exc:
        status = _auth_status(exc)
        await session.close()
        if status in (401, 403):
            raise BlinkAuthError(str(exc), status=status) from exc
        raise


async def close_blink(blink):
    """Close the Blink HTTP session."""
    session = getattr(getattr(blink, "auth", None), "session", None)
    if session is not None and not session.closed:
        await session.close()


def _sync_module(blink, name):
    try:
        return blink.sync[name]
    except KeyError as exc:
        known = ", ".join(blink.sync.keys()) or "none"
        raise BlinkAuthError(
            f"Sync module '{name}' was not found. Known modules: {known}."
        ) from exc


async def download_new_clips(blink, config, retry_if_empty=False):
    """Request one manifest and save clips that are not in the state file."""
    blink_config = config["blink"]
    sync = _sync_module(blink, blink_config["sync_module"])
    if not sync.local_storage:
        LOGGER.error("Local storage is not active on %s.", sync.name)
        return []
    try:
        ready = await sync.update_local_storage_manifest()
    except Exception as exc:
        status = _auth_status(exc)
        if status in (401, 403):
            raise BlinkAuthError(str(exc), status=status) from exc
        raise
    if not ready:
        LOGGER.warning("The local storage manifest is not ready.")
        return []
    return await _save_unseen(sync, blink, blink_config, retry_if_empty)


async def download_latest_clip(blink, config):
    """Download the newest clip. Ignore state.json and the age window."""
    blink_config = config["blink"]
    sync = _sync_module(blink, blink_config["sync_module"])
    if not sync.local_storage:
        LOGGER.error("Local storage is not active on %s.", sync.name)
        return []
    try:
        ready = await sync.update_local_storage_manifest()
    except Exception as exc:
        status = _auth_status(exc)
        if status in (401, 403):
            raise BlinkAuthError(str(exc), status=status) from exc
        raise
    if not ready:
        LOGGER.warning("The local storage manifest is not ready.")
        return []
    manifest = list(sync._local_storage["manifest"])
    if not manifest:
        LOGGER.warning("The startup test found no clips.")
        return []
    latest = max(manifest, key=lambda item: item.created_at)
    LOGGER.info(
        "Startup test downloads clip %s from %s.",
        latest.id,
        latest.created_at.isoformat(),
    )
    download_dir = blink_config["download_dir"]
    os.makedirs(download_dir, exist_ok=True)
    clip = await _download_one(blink, latest, download_dir)
    if clip is None:
        return []
    state_path = blink_config["state_file"]
    processed = load_state(state_path)
    processed.add(clip.clip_id)
    save_state(state_path, processed)
    return [clip]


async def _save_unseen(sync, blink, blink_config, retry_if_empty):
    state_path = blink_config["state_file"]
    max_age_seconds = int(blink_config["max_clip_age_seconds"])
    processed = load_state(state_path)
    pending = _pending_clips(sync._local_storage["manifest"], processed, max_age_seconds)
    if not pending and retry_if_empty:
        wait_seconds = int(blink_config["retry_wait_seconds"])
        LOGGER.info("No new clip yet. Wait %s seconds and request the manifest again.", wait_seconds)
        await asyncio.sleep(wait_seconds)
        ready = await sync.update_local_storage_manifest()
        if not ready:
            return []
        pending = _pending_clips(sync._local_storage["manifest"], processed, max_age_seconds)
    LOGGER.info(
        "Found %s clip(s) from the last %s seconds.",
        len(pending),
        max_age_seconds,
    )
    download_dir = blink_config["download_dir"]
    os.makedirs(download_dir, exist_ok=True)
    saved = []
    for item in pending:
        clip = await _download_one(blink, item, download_dir)
        if clip is None:
            continue
        processed.add(clip.clip_id)
        save_state(state_path, processed)
        saved.append(clip)
        await asyncio.sleep(2)
    return saved


def _clip_path(item, download_dir):
    created = item.created_at.strftime("%Y%m%d_%H%M%S")
    file_name = f"{_safe_part(item.name)}_{created}_{item.id}.mp4"
    return os.path.join(download_dir, file_name)


async def _refresh_manifest(sync):
    """Request one local-storage manifest."""
    try:
        ready = await sync.update_local_storage_manifest()
    except Exception as exc:
        status = _auth_status(exc)
        if status in (401, 403):
            raise BlinkAuthError(str(exc), status=status) from exc
        raise
    if not ready:
        LOGGER.warning("The local storage manifest is not ready.")
        return None
    return sync._local_storage["manifest"]


async def download_recent_days(blink, config, days, download_dir):
    """Download every manifest clip from the last N days. Do not update state.json."""
    blink_config = config["blink"]
    sync = _sync_module(blink, blink_config["sync_module"])
    if not sync.local_storage:
        LOGGER.error("Local storage is not active on %s.", sync.name)
        return []
    manifest = await _refresh_manifest(sync)
    if manifest is None:
        return []
    max_age_seconds = int(days) * 24 * 60 * 60
    pending = [item for item in manifest if _is_recent(item.created_at, max_age_seconds)]
    pending.sort(key=lambda item: item.created_at)
    LOGGER.info("Found %s clip(s) from the last %s days.", len(pending), days)
    os.makedirs(download_dir, exist_ok=True)
    saved = []
    for index, item in enumerate(pending, start=1):
        path = _clip_path(item, download_dir)
        if os.path.exists(path) and os.path.getsize(path) > 0:
            LOGGER.info("Already saved %s/%s %s.", index, len(pending), path)
            saved.append(
                SavedClip(
                    clip_id=str(item.id),
                    path=path,
                    camera_name=item.name,
                    created_at=item.created_at.isoformat(),
                )
            )
            continue
        LOGGER.info("Downloading %s/%s clip %s.", index, len(pending), item.id)
        clip = await _download_one(blink, item, download_dir)
        if clip is None:
            continue
        saved.append(clip)
        await asyncio.sleep(2)
    return saved


async def _download_one(blink, item, download_dir):
    path = _clip_path(item, download_dir)
    try:
        prepared = await item.prepare_download(blink)
        if not prepared:
            LOGGER.error("Blink did not stage clip %s.", item.id)
            return None
        wrote = await item.download_video(blink, path)
    except Exception as exc:
        status = _auth_status(exc)
        if status in (401, 403):
            raise BlinkAuthError(str(exc), status=status) from exc
        LOGGER.exception("Download failed for clip %s.", item.id)
        return None
    if not wrote or not os.path.exists(path):
        LOGGER.error("Clip %s did not save.", item.id)
        return None
    LOGGER.info("Saved clip %s to %s.", item.id, path)
    return SavedClip(
        clip_id=str(item.id),
        path=path,
        camera_name=item.name,
        created_at=item.created_at.isoformat(),
    )
