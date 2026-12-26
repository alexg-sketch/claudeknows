"""The chat page's server, tested with the demo model (no download)."""
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "chat"))
import server  # noqa: E402


def _post(port, path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=10)


def test_clean_messages_drops_bad_items():
    raw = [{"role": "user", "content": "hi"}, {"role": "tool", "content": "x"}, {"role": "user"}, "junk",
           {"role": "assistant", "content": "hello", "extra": 1}]
    assert server.clean_messages(raw) == [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    assert server.clean_messages("nope") == []


def test_page_info_and_streamed_reply():
    srv = server.start(server.DemoModel(), port=0)
    port = srv.server_address[1]
    try:
        page = urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=10).read().decode()
        assert "Qwen chat" in page
        info = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/info", timeout=10))
        assert info["device"] == "none"
        lines = [json.loads(l) for l in _post(port, "/chat", {"messages": [{"role": "user", "content": "hey"}]})
                 .read().decode().splitlines() if l.strip()]
        text = "".join(l.get("text", "") for l in lines)
        assert "hey" in text and lines[-1]["done"] is True
        try:
            _post(port, "/chat", {"messages": []})
            assert False, "empty chat should be refused"
        except urllib.error.HTTPError as e:
            assert e.code == 400
    finally:
        srv.shutdown()
        srv.server_close()
