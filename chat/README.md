# Chat page (Qwen and OLMoE)

A clean chat page for the abliterated Qwen2.5-1.5B model
(`clinicalbuckets123/Qwen2.5-1.5B-Instruct-abliterated`). Replies appear word by word, chats are
saved in your browser, and there's a Stop button, Try again, Copy, and a Settings panel
(instructions for the model, creativity, reply length). Light and dark mode follow your computer.

## Your OLMoE model

The same page also works with your abliterated OLMoE
(`clinicalbuckets123/OLMoE-1B-7B-0125-Instruct-abliterated`). It is much bigger than Qwen (about 14 GB),
so **use Colab**: open `notebooks/olmoe_chat.ipynb`, set a **T4 GPU** runtime, check the `HF_TOKEN`
secret has Notebook access, then **Run all** and click **Open OLMoE chat** at the bottom. The download
takes a few minutes the first time each Colab session.

On a computer with 16 GB of memory or more you can instead start **`Start OLMoE chat.bat`** (or
`python server.py --model olmoe`). It warns you first if the computer has too little memory. Expect it to
be slow on a CPU. OLMoE chats are saved separately from Qwen chats.

## On your Windows laptop (Qwen)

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
