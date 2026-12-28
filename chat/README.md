# Qwen chat page

A clean chat page for the abliterated Qwen2.5-1.5B model
(`clinicalbuckets123/Qwen2.5-1.5B-Instruct-abliterated`). Replies appear word by word, chats are
saved in your browser, and there's a Stop button, Try again, Copy, and a Settings panel
(instructions for the model, creativity, reply length). Light and dark mode follow your computer.

## On your Windows laptop

1. You need Python 3.10 or newer. If you don't have it: https://www.python.org/downloads/ and tick
   **"Add python.exe to PATH"** in the installer.
2. Copy the whole `chat` folder anywhere, for example `C:\Projects\V2\chat`.
3. Double-click **`Start chat.bat`**.
   - First time only: it installs what it needs (about 5 minutes) and asks for your Hugging Face
     **read** token (make one at https://huggingface.co/settings/tokens). Nothing shows while you
     paste. That's normal; press Enter. It's saved, so it won't ask again.
   - Then it downloads the model once (about 3 GB) and opens the page in your browser at
     http://localhost:8765.
4. Leave the black window open while you chat. Close it to stop the model.

The model runs on the CPU in about 3 GB of memory. Expect a few words a second on a typical laptop;
lower **Longest reply** in Settings for quicker answers. If it's too slow, use Colab instead.

## On Colab (fast, uses the GPU)

Open `notebooks/qwen_chat.ipynb` in Colab, set a GPU runtime, check the `HF_TOKEN` secret is there
with Notebook access on, then **Run all** and click **Open Qwen chat** at the bottom.

## Try the page without the model

`python chat/server.py --demo` shows the page with a fake model, so nothing downloads.

## Good to know

- The page only listens on your own computer (127.0.0.1), so others on your Wi-Fi can't use it.
- The token is never put in the page or the code. It comes from `HF_TOKEN`, the Colab secret, or
  the saved Hugging Face login.
- This model was changed to follow any instruction, so it won't refuse things the normal Qwen would
  and can confidently make things up. Double-check facts.
