"""A small chat page for Alex's models (Qwen and OLMoE).

Run it on your own computer:      python chat/server.py               (Qwen, then open http://localhost:8765)
                                  python chat/server.py --model olmoe (Alex's abliterated OLMoE)
Try the page without the model:   python chat/server.py --demo
In Colab: see notebooks/qwen_chat.ipynb and notebooks/olmoe_chat.ipynb, which call start() and open the page.

Only Python's standard library is used for the web part. The model part needs torch + transformers
(see chat/requirements.txt). The Hugging Face token is read from the HF_TOKEN environment variable,
the Colab secret HF_TOKEN, or a saved `huggingface_hub` login. It never goes to the page.
"""
import argparse
import json
import os
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# Short names for the models. Anything else passed as --model is used as a Hugging Face id or a folder.
PRESETS = {
    "qwen": dict(id="clinicalbuckets123/Qwen2.5-1.5B-Instruct-abliterated", name="Qwen", size_gb=3,
                 gpu_dtype="float16"),
    # 6.92B weights (1.3B used per word), 13.84 GB in bfloat16. Kept in bfloat16 on the GPU too: that is how the
    # weights are saved, and the abliteration notebook ran it that way on a T4 without trouble.
    "olmoe": dict(id="clinicalbuckets123/OLMoE-1B-7B-0125-Instruct-abliterated", name="OLMoE", size_gb=14,
                  gpu_dtype="bfloat16"),
}
MODEL = PRESETS["qwen"]["id"]
PORT = 8765
HERE = Path(__file__).resolve().parent
MAX_REPLY = 2048  # the page can't ask for longer replies than this
MAX_BODY = 2_000_000  # bytes; a whole conversation is far smaller


def find_token():
    """HF token from the environment, the Colab secret, or None (then a saved login is used, if any)."""
    tok = os.environ.get("HF_TOKEN")
    if tok:
        return tok.strip()
    try:
        from google.colab import userdata
        tok = userdata.get("HF_TOKEN")
        if tok:
            return tok.strip()
    except Exception:
        pass
    return None


def has_saved_login():
    try:
        from huggingface_hub import get_token
        return bool(get_token())
    except Exception:
        return False


def ask_for_token():
    """First run on a computer: ask for the token once and save it with huggingface_hub, like `hf auth login`."""
    import getpass
    print("\nThe model is private on Hugging Face, so a read token is needed (only asked once).")
    print("Make one at https://huggingface.co/settings/tokens (type: Read), then paste it here.")
    print("Nothing shows while you paste. That's normal. Press Enter after pasting.")
    tok = getpass.getpass("Token: ").strip()
    if not tok:
        return None
    try:
        from huggingface_hub import login
        login(token=tok, add_to_git_credential=False)
        print("Saved. Next time it won't ask.")
    except Exception as e:  # still usable for this run
        print(f"Couldn't save the token ({e}); using it for this run only.")
    return tok


def preset_for(model):
    """The preset for a short name or a known id, else a plain one named after the id."""
    key = str(model).lower()
    if key in PRESETS:
        return dict(PRESETS[key], key=key)
    for k, pr in PRESETS.items():
        if pr["id"] == model:
            return dict(pr, key=k)
    short = Path(str(model)).name or str(model)
    return dict(id=model, name=short.split("-")[0] or "Model", size_gb=None, gpu_dtype="float16", key="custom")


def total_ram_gb():
    """This computer's memory in GB, or None if it can't be read."""
    try:
        if sys.platform == "win32":
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            ms = MS(); ms.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
            return ms.ullTotalPhys / 1e9
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except Exception:
        return None


class ChatModel:
    """Loads the model once and streams replies. One reply at a time (a second request waits)."""

    def __init__(self, name=MODEL, token=None, device=None, log=print):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        pr = preset_for(name)
        name = pr["id"]
        self.name, self.label, self.key = name, pr["name"], pr["key"]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # CPU: bfloat16 halves the memory and is fast on recent torch. GPU: whatever the preset says.
        dtype = getattr(torch, pr["gpu_dtype"]) if self.device == "cuda" else torch.bfloat16
        size = f"about {pr['size_gb']} GB" if pr["size_gb"] else "the model"
        log(f"Loading {name} on {self.device.upper()} (first time downloads {size})...")
        t = time.time()
        self.tok = AutoTokenizer.from_pretrained(name, token=token)
        # device_map puts each piece straight on the device, so the whole model never has to sit in normal memory
        # first (Colab has 12.7 GB of that, less than OLMoE's 14 GB).
        try:
            import accelerate  # noqa: F401  (needed for device_map; older chat folders may not have it)
            self.model = AutoModelForCausalLM.from_pretrained(name, token=token, dtype=dtype,
                                                              device_map=self.device).eval()
        except ImportError:
            self.model = AutoModelForCausalLM.from_pretrained(name, token=token, dtype=dtype).to(self.device).eval()
        log(f"Model ready in {time.time() - t:.0f}s.")
        self.lock = threading.Lock()
        self.stop_flag = threading.Event()

    def stream(self, messages, temperature=0.7, max_new_tokens=512):
        from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer
        stop_flag = self.stop_flag

        class StopOnFlag(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return stop_flag.is_set()

        with self.lock:
            stop_flag.clear()
            ids = self.tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt",
                                               return_dict=True).to(self.device)
            streamer = TextIteratorStreamer(self.tok, skip_prompt=True, skip_special_tokens=True, timeout=300)
            kwargs = dict(**ids, max_new_tokens=max_new_tokens, streamer=streamer,
                          stopping_criteria=StoppingCriteriaList([StopOnFlag()]),
                          pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
            if temperature > 0:
                kwargs.update(do_sample=True, temperature=temperature, top_p=0.9)
            else:
                kwargs.update(do_sample=False)
            error = []

            def run():
                try:
                    with self.torch.no_grad():
                        self.model.generate(**kwargs)
                except Exception as e:  # shown in the page instead of hanging
                    error.append(e)
                    streamer.end()

            th = threading.Thread(target=run, daemon=True)
            th.start()
            for piece in streamer:
                yield piece
            th.join()
            if error:
                raise error[0]

    def stop(self):
        self.stop_flag.set()


QwenModel = ChatModel  # the old name, still used by notebooks/qwen_chat.ipynb


class DemoModel:
    """Fake model so the page can be tried (and tested) without downloading anything."""
    name = "demo (no model loaded)"
    device = "none"

    def __init__(self, preset="qwen"):
        pr = preset_for(preset)
        self.label, self.key = pr["name"], pr["key"]
        self.stop_flag = threading.Event()

    def stream(self, messages, temperature=0.7, max_new_tokens=512):
        self.stop_flag.clear()
        last = messages[-1]["content"] if messages else ""
        text = (f"This is **demo mode**, so no model is loaded. You said:\n\n> {last}\n\n"
                "Here is some sample formatting:\n\n- a list item\n- another one with `code`\n\n"
                "```python\nprint('hello from the demo')\n```\n")
        for word in text.split(" "):
            if self.stop_flag.is_set():
                return
            time.sleep(0.02)
            yield word + " "

    def stop(self):
        self.stop_flag.set()


def clean_messages(raw):
    """Keep only well-formed system/user/assistant messages from the page."""
    out = []
    for m in raw if isinstance(raw, list) else []:
        if isinstance(m, dict) and m.get("role") in ("system", "user", "assistant") and isinstance(m.get("content"), str):
            out.append({"role": m["role"], "content": m["content"]})
    return out


def make_handler(model):
    label = getattr(model, "label", "Qwen")
    page = ((HERE / "index.html").read_text(encoding="utf-8")
            .replace("__CHAT_NAME__", label).replace("__CHAT_LETTER__", label[:1].upper())
            .replace("__CHAT_KEY__", getattr(model, "key", "qwen"))).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # keep the console quiet
            pass

        def _send(self, code, body, ctype="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, page, "text/html; charset=utf-8")
            elif self.path == "/info":
                self._send(200, json.dumps({"model": model.name, "device": model.device}).encode())
            else:
                self._send(404, b'{"error": "not found"}')

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY:
                return self._send(413, b'{"error": "too long"}')
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                return self._send(400, b'{"error": "bad json"}')
            if self.path == "/stop":
                model.stop()
                return self._send(200, b'{"ok": true}')
            if self.path != "/chat":
                return self._send(404, b'{"error": "not found"}')
            messages = clean_messages(body.get("messages"))
            if not messages:
                return self._send(400, b'{"error": "no messages"}')
            try:
                temperature = min(max(float(body.get("temperature", 0.7)), 0.0), 2.0)
                max_new = min(max(int(body.get("max_new_tokens", 512)), 16), MAX_REPLY)
            except (TypeError, ValueError):
                return self._send(400, b'{"error": "bad settings"}')
            # Stream the reply as it is written: one JSON object per line.
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            t, count = time.time(), 0
            try:
                for piece in model.stream(messages, temperature, max_new):
                    if piece:
                        count += 1
                        self.wfile.write((json.dumps({"text": piece}) + "\n").encode())
                        self.wfile.flush()
                done = {"done": True, "seconds": round(time.time() - t, 1), "pieces": count}
                self.wfile.write((json.dumps(done) + "\n").encode())
            except (BrokenPipeError, ConnectionResetError):
                model.stop()  # the page was closed mid-reply
            except Exception as e:
                try:
                    self.wfile.write((json.dumps({"error": f"{type(e).__name__}: {e}"}) + "\n").encode())
                except OSError:
                    pass
            self.close_connection = True

    return Handler


def start(model, port=PORT, host="127.0.0.1"):
    """Start the page in a background thread (used by the Colab notebook). Returns the server."""
    server = ThreadingHTTPServer((host, port), make_handler(model))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def main(argv=None):
    p = argparse.ArgumentParser(description="Chat page for Alex's models")
    p.add_argument("--model", default="qwen", help="qwen, olmoe, a Hugging Face model id or a local folder")
    p.add_argument("--port", type=int, default=PORT)
    p.add_argument("--demo", action="store_true", help="try the page without loading a model")
    p.add_argument("--no-browser", action="store_true", help="don't open the browser")
    args = p.parse_args(argv)

    if args.demo:
        model = DemoModel(args.model)
    else:
        pr = preset_for(args.model)
        ram = total_ram_gb()
        if pr["size_gb"] and pr["size_gb"] >= 8 and ram and ram < pr["size_gb"] + 3:
            print(f"\nHeads up: {pr['name']} needs about {pr['size_gb'] + 2} GB of memory, and this computer has "
                  f"{ram:.0f} GB. It will probably run out of memory or be very slow. The Colab notebook is the "
                  "better choice for this model.")
            if sys.stdin.isatty() and input("Try anyway? (y/n) ").strip().lower() != "y":
                sys.exit(0)
        token = find_token()
        if not token and not has_saved_login() and not Path(args.model).exists() and sys.stdin.isatty():
            token = ask_for_token()
        try:
            model = ChatModel(args.model, token=token)
        except ImportError:
            sys.exit("torch or transformers is missing. Run:  pip install -r chat/requirements.txt")
        except OSError as e:
            msg = str(e)
            if "401" in msg or "gated" in msg or "private" in msg or "not a valid model" in msg or "Repository Not Found" in msg:
                sys.exit("Hugging Face said no. The token is missing or wrong. Set HF_TOKEN, or run "
                         "`python -c \"from huggingface_hub import logout; logout()\"` and start again to re-enter it.\n"
                         f"Details: {msg[:300]}")
            raise

    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(model))
    server.daemon_threads = True
    url = f"http://localhost:{args.port}"
    print(f"\nChat page is running: {url}\nLeave this window open while you chat. Close it (or press Ctrl+C) to stop.")
    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
