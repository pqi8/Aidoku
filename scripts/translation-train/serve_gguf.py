#!/usr/bin/env python3
"""
Lightweight HTTP Range-capable static file server + translation telemetry collector
for serving exported fine-tuned GGUF models and receiving live chapter translation logs
over Home LAN or Tailscale from iOS devices running Aidoku.

Default bind: 0.0.0.0:11436
Default exports root: /Users/pqi-mbp/aidoku-translation-train/exports
Default logs dir: /Users/pqi-mbp/aidoku-translation-train/live_logs
"""

from __future__ import annotations

import argparse
import datetime as dt
import functools
import http.server
import json
import os
import re
import socketserver
import sys
import threading
from pathlib import Path
from typing import Any

DEFAULT_EXPORT_DIR = Path("/Users/pqi-mbp/aidoku-translation-train/exports")
DEFAULT_LOGS_DIR = Path("/Users/pqi-mbp/aidoku-translation-train/live_logs")
DEFAULT_EVAL_DIR = Path("/Users/pqi-mbp/aidoku-translation-train/reports/live_eval_latest")
RANGE_RE = re.compile(r"bytes=(\d*)-(\d*)")
MAX_LOG_BODY_BYTES = 8 * 1024 * 1024


class TelemetryLogStore:
    """Thread-safe append-only JSONL store with eventId deduplication."""

    def __init__(self, logs_dir: Path) -> None:
        self.logs_dir = logs_dir
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.events_path = self.logs_dir / "events.jsonl"
        self._lock = threading.Lock()
        self._seen_ids: set[str] = set()
        self._total_events = 0
        self._unique_chapters: set[str] = set()
        self._load_existing_index()

    def _load_existing_index(self) -> None:
        if not self.events_path.is_file():
            return
        try:
            with self.events_path.open("r", encoding="utf-8") as f:
                for line in f:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        rec = json.loads(s)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(rec, dict):
                        continue
                    self._total_events += 1
                    ev_id = rec.get("eventId")
                    if isinstance(ev_id, str) and ev_id:
                        self._seen_ids.add(ev_id)
                    ch_key = rec.get("chapterKey")
                    if isinstance(ch_key, str) and ch_key:
                        self._unique_chapters.add(ch_key)
        except OSError as exc:
            sys.stderr.write(f"[serve_gguf] Warning loading existing log index: {exc}\n")

    def append_events(self, events: list[dict[str, Any]], client_ip: str) -> dict[str, int]:
        received_at = dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")
        accepted = 0
        duplicates = 0
        lines_to_write: list[str] = []

        with self._lock:
            for raw in events:
                if not isinstance(raw, dict):
                    continue
                ev_id = raw.get("eventId")
                if isinstance(ev_id, str) and ev_id:
                    if ev_id in self._seen_ids:
                        duplicates += 1
                        continue
                    self._seen_ids.add(ev_id)

                enriched = dict(raw)
                enriched.setdefault("receivedAt", received_at)
                enriched.setdefault("clientIp", client_ip)
                lines_to_write.append(json.dumps(enriched, ensure_ascii=False))

                self._total_events += 1
                accepted += 1
                ch_key = enriched.get("chapterKey")
                if isinstance(ch_key, str) and ch_key:
                    self._unique_chapters.add(ch_key)

            if lines_to_write:
                self.logs_dir.mkdir(parents=True, exist_ok=True)
                with self.events_path.open("a", encoding="utf-8") as f:
                    f.write("\n".join(lines_to_write) + "\n")
                    f.flush()

            total = self._total_events
            chapters = len(self._unique_chapters)

        return {
            "accepted": accepted,
            "duplicates": duplicates,
            "totalEvents": total,
            "uniqueChapters": chapters,
        }

    def stats(self) -> dict[str, Any]:
        with self._lock:
            size_bytes = self.events_path.stat().st_size if self.events_path.is_file() else 0
            return {
                "totalEvents": self._total_events,
                "uniqueChapters": len(self._unique_chapters),
                "eventsPath": str(self.events_path),
                "sizeBytes": size_bytes,
            }


def parse_telemetry_payload(raw_body: bytes) -> list[dict[str, Any]]:
    text = raw_body.decode("utf-8").strip()
    if not text:
        return []
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        events: list[dict[str, Any]] = []
        for line in text.splitlines():
            s = line.strip()
            if not s:
                continue
            item = json.loads(s)
            if isinstance(item, dict):
                events.append(item)
        return events

    if isinstance(parsed, dict):
        if isinstance(parsed.get("events"), list):
            return [e for e in parsed["events"] if isinstance(e, dict)]
        return [parsed]
    if isinstance(parsed, list):
        return [e for e in parsed if isinstance(e, dict)]
    return []


class RangeHTTPRequestHandler(http.server.SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    log_store: TelemetryLogStore | None = None
    eval_dir: Path = DEFAULT_EVAL_DIR

    def _send_bytes(self, status: int, content_type: str, payload: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _send_json(self, status: int, data: dict[str, Any]) -> None:
        payload = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", payload)

    def end_headers(self) -> None:
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        super().end_headers()

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_POST(self) -> None:
        route = self.path.split("?", 1)[0]
        if route != "/api/translation-logs":
            self._send_json(404, {"ok": False, "error": "Not found"})
            return

        if self.log_store is None:
            self._send_json(503, {"ok": False, "error": "Telemetry store not configured"})
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(400, {"ok": False, "error": "Invalid Content-Length"})
            return

        if content_length <= 0 or content_length > MAX_LOG_BODY_BYTES:
            self._send_json(
                413 if content_length > MAX_LOG_BODY_BYTES else 400,
                {"ok": False, "error": f"Body size {content_length} out of bounds"},
            )
            return

        raw_body = self.rfile.read(content_length)
        try:
            events = parse_telemetry_payload(raw_body)
        except Exception as exc:
            self._send_json(400, {"ok": False, "error": f"Invalid JSON payload: {exc}"})
            return

        result = self.log_store.append_events(events, client_ip=self.address_string())
        self._send_json(200, {"ok": True, **result})

    def do_GET(self) -> None:
        route = self.path.split("?", 1)[0]
        if route == "/healthz":
            files = sorted(p.name for p in Path(self.directory).glob("*.gguf"))
            stats = self.log_store.stats() if self.log_store is not None else {}
            self._send_json(
                200,
                {
                    "ok": True,
                    "models": files,
                    "telemetry": self.log_store is not None,
                    "eventCount": stats.get("totalEvents", 0),
                    "uniqueChapters": stats.get("uniqueChapters", 0),
                },
            )
            return

        if route == "/api/translation-logs/stats":
            if self.log_store is None:
                self._send_json(503, {"ok": False, "error": "Telemetry store not configured"})
                return
            self._send_json(200, {"ok": True, **self.log_store.stats()})
            return

        if route in ("/eval", "/eval/"):
            report_file = self.eval_dir / "report.html"
            if report_file.is_file():
                self._send_bytes(200, "text/html; charset=utf-8", report_file.read_bytes())
            else:
                placeholder = (
                    "<!DOCTYPE html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
                    "<title>Aidoku Live Evaluation</title>"
                    "<style>body{font-family:-apple-system,sans-serif;background:#0f1117;color:#e6edf3;padding:32px;}</style></head>"
                    "<body><h1>Aidoku Live Evaluation</h1>"
                    "<p>Automated evaluator is active and waiting for the first synced chapter from Aidoku.</p></body></html>"
                ).encode("utf-8")
                self._send_bytes(200, "text/html; charset=utf-8", placeholder)
            return

        if route in ("/eval/summary.json", "/eval/dpo_candidates.jsonl", "/eval/live_eval_dataset.jsonl"):
            fname = route.rsplit("/", 1)[-1]
            target = self.eval_dir / fname
            if not target.is_file():
                self._send_json(404, {"ok": False, "error": f"{fname} not generated yet"})
                return
            ctype = "application/json; charset=utf-8" if fname.endswith(".json") else "application/x-ndjson; charset=utf-8"
            self._send_bytes(200, ctype, target.read_bytes())
            return

        range_hdr = self.headers.get("Range")
        if not range_hdr:
            super().do_GET()
            return

        path = Path(self.translate_path(self.path))
        if not path.is_file():
            self.send_error(404, "File not found")
            return

        size = path.stat().st_size
        m = RANGE_RE.match(range_hdr.strip())
        if not m:
            self.send_error(416, "Invalid Range header")
            return

        s_str, e_str = m.group(1), m.group(2)
        if not s_str and not e_str:
            self.send_error(416, "Empty Range")
            return
        if s_str:
            start = int(s_str)
            end = int(e_str) if e_str else size - 1
        else:
            suffix = int(e_str)
            start = max(0, size - suffix)
            end = size - 1

        if start < 0 or start >= size or end < start:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{size}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        end = min(end, size - 1)
        length = end - start + 1

        self.send_response(206)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(length))
        self.end_headers()

        with path.open("rb") as f:
            f.seek(start)
            remaining = length
            while remaining > 0:
                chunk = f.read(min(1024 * 1024, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def log_message(self, format: str, *args) -> None:
        sys.stderr.write(f"[serve_gguf] {self.address_string()} - {format % args}\n")


class ThreadingTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


def install_launch_agent(port: int, export_dir: Path, logs_dir: Path, python_exe: str) -> None:
    plist_dir = Path.home() / "Library" / "LaunchAgents"
    plist_dir.mkdir(parents=True, exist_ok=True)
    plist_path = plist_dir / "com.pqi.aidoku-gguf-server.plist"
    script_path = Path(__file__).resolve()
    log_path = export_dir.parent / "logs" / "gguf-server.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    plist = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>com.pqi.aidoku-gguf-server</string>
    <key>ProgramArguments</key>
    <array>
        <string>{python_exe}</string>
        <string>{script_path}</string>
        <string>--port</string>
        <string>{port}</string>
        <string>--dir</string>
        <string>{export_dir}</string>
        <string>--logs-dir</string>
        <string>{logs_dir}</string>
    </array>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <true/>
    <key>StandardOutPath</key>
    <string>{log_path}</string>
    <key>StandardErrorPath</key>
    <string>{log_path}</string>
</dict>
</plist>
"""
    plist_path.write_text(plist, encoding="utf-8")
    uid = os.getuid()
    domain = f"gui/{uid}"
    service = f"{domain}/com.pqi.aidoku-gguf-server"
    os.system(f"launchctl bootout '{service}' 2>/dev/null || launchctl unload '{plist_path}' 2>/dev/null || true")
    rc = os.system(f"launchctl bootstrap '{domain}' '{plist_path}' 2>/dev/null")
    if rc != 0:
        os.system(f"launchctl kickstart -k '{service}' 2>/dev/null || launchctl load -w '{plist_path}'")
    print(f"Installed & started LaunchAgent: {plist_path}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Serve exported GGUF models & collect live translation logs over LAN/Tailscale HTTP.")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=11436)
    ap.add_argument("--dir", type=Path, default=DEFAULT_EXPORT_DIR)
    ap.add_argument("--logs-dir", type=Path, default=DEFAULT_LOGS_DIR)
    ap.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    ap.add_argument("--install-launchd", action="store_true")
    args = ap.parse_args()

    args.dir.mkdir(parents=True, exist_ok=True)
    args.logs_dir.mkdir(parents=True, exist_ok=True)
    args.eval_dir.mkdir(parents=True, exist_ok=True)
    if args.install_launchd:
        install_launch_agent(args.port, args.dir, args.logs_dir, sys.executable)
    else:
        store = TelemetryLogStore(args.logs_dir)
        handler_cls = type(
            "BoundRangeHTTPRequestHandler",
            (RangeHTTPRequestHandler,),
            {"log_store": store, "eval_dir": args.eval_dir},
        )
        handler = functools.partial(handler_cls, directory=str(args.dir))
        with ThreadingTCPServer((args.host, args.port), handler) as httpd:
            print(
                f"[serve_gguf] Serving {args.dir} and collecting logs into {args.logs_dir} on http://{args.host}:{args.port}",
                flush=True,
            )
            httpd.serve_forever()
