"""A small chat page for Alex's Qwen model.

Run it on your own computer:      python chat/server.py        (then open http://localhost:8765)
Try the page without the model:   python chat/server.py --demo
In Colab: see notebooks/qwen_chat.ipynb, which calls start() and opens the page in a new tab.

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

MODEL = "clinicalbuckets123/Qwen2.5-1.5B-Instruct-abliterated"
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


class QwenModel:
    """Loads the model once and streams replies. One reply at a time (a second request waits)."""

    def __init__(self, name=MODEL, token=None, device=None, log=print):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.name = name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # GPU: float16. CPU: bfloat16 halves the memory (about 3 GB instead of 6 GB) and is fast on recent torch.
        dtype = torch.float16 if self.device == "cuda" else torch.bfloat16
        log(f"Loading {name} on {self.device.upper()} (first time downloads about 3 GB)...")
        t = time.time()
        self.tok = AutoTokenizer.from_pretrained(name, token=token)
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


class DemoModel:
    """Fake model so the page can be tried (and tested) without downloading anything."""
    name = "demo (no model loaded)"
    device = "none"

    def __init__(self):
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
    page = (HERE / "index.html").read_bytes()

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
    p = argparse.ArgumentParser(description="Chat page for the Qwen model")
    p.add_argument("--model", default=MODEL, help="Hugging Face model id or a local folder")
    p.add_argument("--port", type=int, default=PORT)
    p.add_argument("--demo", action="store_true", help="try the page without loading a model")
    p.add_argument("--no-browser", action="store_true", help="don't open the browser")
    args = p.parse_args(argv)

    if args.demo:
        model = DemoModel()
    else:
        token = find_token()
        if not token and not has_saved_login() and not Path(args.model).exists() and sys.stdin.isatty():
            token = ask_for_token()
        try:
            model = QwenModel(args.model, token=token)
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
