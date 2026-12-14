# Blink AI Doorbell Notifier

This program downloads a new Blink Sync Module clip. It assigns one CLIP bucket. It sends that bucket and a thumbnail to your phone.

At startup, the program downloads the newest clip and classifies it. That run ignores `state.json` and the 5-minute limit. Later runs start from a Blink notification. Those runs download a clip only when its id is new and its timestamp is from the last 5 minutes.

## Requirements

- Python 3.10 or newer
- A Blink Sync Module with local storage
- The Blink app on an Android phone
- MacroDroid on that phone
- The ntfy app on the phone that receives alerts

## Install

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Configure

Edit `config.yaml`.

- Set `blink.sync_module` to the Sync Module name from the Blink app.
- Set `ntfy.trigger_topic_url` to a private topic. MacroDroid posts to this topic.
- Set `ntfy.topic_url` to a different private topic. The phone subscribes to this topic.

Set these environment variables for the first login:

```
BLINK_USERNAME
BLINK_PASSWORD
```

Blink may send a 2FA pin. Set `BLINK_2FA_PIN` before you start the program, or type the pin when the program asks. The program saves the session in `creds.json`. That file stays on this PC.

You can also set `NTFY_TOPIC_URL` and `NTFY_TRIGGER_TOPIC_URL`. Those values replace the topics in `config.yaml`.

## Run

```
python main.py
```

The first start downloads the CLIP weights. That download is about 350 MB.

## Phone setup

1. Install MacroDroid.
2. Grant MacroDroid notification access.
3. Exempt MacroDroid from battery optimization.
4. In the Blink app, arm the system. Enable motion detection. Enable motion notifications.
5. Create a macro. Set the trigger to Notification Received. Select the Blink app. The package name is `com.immediasemi.android.blink`.
6. Enable "Prevent multiple triggers" for 30 seconds.
7. Add an HTTP Request action. Use POST. Send it to your trigger topic URL, for example `https://ntfy.sh/your-trigger-topic`. Set the body to `{not_title}`. That value is the camera name.
8. Install the ntfy app. Subscribe to the alert topic. Do not subscribe the pipeline to its own alert topic.
9. Walk through the camera view. Open `https://ntfy.sh/your-trigger-topic/json?poll=1` and confirm one message.

The program waits 25 seconds after the trigger. It then requests the clip list. It downloads a clip when the id is missing from `state.json` and `created_at` is within `max_clip_age_seconds` (300 seconds). It sends an alert for these buckets:

- `PERSON_AT_DOOR`
- `PERSON_GOING_IN`
- `PERSON_GOING_OUT`
- `PACKAGE_DELIVERY`
- `PERSON_ACROSS_THE_WAY`
- `NEIGHBOR_ENTERING`
- `NEIGHBOR_EXITING`
- `PERSON_LEAVING_AREA`

Change `clip_wait_seconds` when your Blink clip length is not 15 seconds. Use the clip length plus about 10 seconds.

## Check the buckets

Download the last 30 days of clips. This command ignores `state.json` and the 5-minute limit. It does not change `state.json`.

```
python download_month.py
```

The files go in `eval_clips`. Move each file into the folder for its true bucket, such as `eval_clips\PERSON_GOING_IN`. Use `--days 30` to change the window and `--output eval_clips` to change the folder.

```
python eval.py --clips eval_clips
```

Read the accuracy lines. Edit the prompt sentences in `classifier/clip_classifier.py` when a bucket is often wrong. Run the command again.

## Limits

- The manifest call returns every clip id. The program downloads clips from the last 5 minutes that are missing from `state.json`.
- A missed phone notification leaves that clip on the Sync Module. This program has no backup poll.
- A delete of old clips on the Sync Module keeps that list smaller. This program does not delete clips.
- Blink can lock the account after repeated login failures. The program waits 30 minutes after an authentication error.
- The phone must stay on so MacroDroid can post the trigger.
