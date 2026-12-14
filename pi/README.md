# The robot side (Raspberry Pi 5)

The Pi is the robot's eyes. It films and uploads; the heavy thinking (finding, guessing, the
morning questions, training) happens in Colab. Later it can also recognise things live.

| File | What it does |
| --- | --- |
| `record.py` | About 1 photo per second, drops blurry and repeated ones, saves them to `~/claudeknows/footage/<date>/` |
| `upload.sh` | Sends finished days to Drive `claudeknows_models/robot_footage/<date>/`, where the daily notebook finds them |
| `recognise.py` | Runs your exported detector on the camera and prints what it sees (phase 6) |

Driving is not here yet: that waits for the robot body and motors.

## One-time setup (about 20 minutes)

Do these in a terminal on the Pi (Raspberry Pi OS, 64-bit).

1. Get the code:
   `git clone https://github.com/alexg-sketch/claudeknows ~/claudeknows-code`
2. Install what the scripts need:
   `sudo apt update && sudo apt install -y python3-picamera2 python3-opencv rclone`
3. Check the camera works: `rpicam-hello -t 3000` (a preview for 3 seconds).
4. Try filming without uploading: `python3 ~/claudeknows-code/pi/record.py --minutes 1`
   It prints how many photos it kept. They are in `~/claudeknows/footage/`.
5. Connect Google Drive (rclone):
   - Run `rclone config`, press `n` (new remote), name it **gdrive**, pick **drive** (Google Drive),
     press Enter for client id and secret, choose scope **1** (full access), and Enter through the rest.
   - When it asks to open a browser, say yes and sign in with your **main** Google account (the one
     that owns the shared `claudeknows_models` folder), not the Colab account, whose Drive is full.
   - Check it: `rclone lsd gdrive:claudeknows_models` should list the folder's subfolders.
6. Try an upload: `bash ~/claudeknows-code/pi/upload.sh` (today's folder is skipped on purpose;
   it uploads finished days only).

## Every day, automatically (optional)

Run `crontab -e` and add these two lines. They film for 15 minutes at 2 pm and upload at 1 am:

```
0 14 * * * python3 /home/pi/claudeknows-code/pi/record.py --minutes 15 >> /home/pi/claudeknows/record.log 2>&1
0 1 * * *  bash /home/pi/claudeknows-code/pi/upload.sh >> /home/pi/claudeknows/upload.log 2>&1
```

(Change `/home/pi` if your Pi user has another name: `echo $HOME` shows it.)

## Live recognition (phase 6)

1. In Colab, the grow notebook's last step exports `my_things.onnx` and `my_things.json` to Drive
   `claudeknows_models/my_things/`.
2. Copy them to the Pi: `rclone copy gdrive:claudeknows_models/my_things/pi ~/claudeknows/model`
3. `pip install onnxruntime --break-system-packages` (once)
4. `cd ~/claudeknows-code/pi && python3 recognise.py ~/claudeknows/model/my_things`
   It prints lines like `keys (0.82) left, near` with how long each photo took. Ctrl+C stops it.
