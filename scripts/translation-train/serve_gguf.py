#!/usr/bin/env python3
"""
Lightweight HTTP Range-capable static file server for serving exported fine-tuned
GGUF translation models over the local LAN to iOS devices running Aidoku.

Default bind: 0.0.0.0:11436
Default root: /Users/pqi-mbp/aidoku-translation-train/exports
"""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import os
import re
import socketserver
import sys
from pathlib import Path

DEFAULT_EXPORT_DIR = Path("/Users/pqi-mbp/aidoku-translation-train/exports")
RANGE_RE = re.compile(r"bytes=(\d*)-(\d*)")


class RangeHTTPRequestHandler(http.server.SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def end_headers(self) -> None:
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Access-Control-Allow-Origin", "*")
        super().end_headers()

    def do_GET(self) -> None:
        if self.path.split("?", 1)[0] == "/healthz":
            files = sorted(p.name for p in Path(self.directory).glob("*.gguf"))
            payload = json.dumps({"ok": True, "models": files}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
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


def install_launch_agent(port: int, export_dir: Path, python_exe: str) -> None:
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
    os.system(f"launchctl unload '{plist_path}' 2>/dev/null || true")
    os.system(f"launchctl load -w '{plist_path}'")
    print(f"Installed & started LaunchAgent: {plist_path}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Serve exported GGUF models over LAN HTTP.")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=11436)
    ap.add_argument("--dir", type=Path, default=DEFAULT_EXPORT_DIR)
    ap.add_argument("--install-launchd", action="store_true")
    args = ap.parse_args()

    args.dir.mkdir(parents=True, exist_ok=True)
    if args.install_launchd:
        install_launch_agent(args.port, args.dir, sys.executable)
    else:
        handler = functools.partial(RangeHTTPRequestHandler, directory=str(args.dir))
        with ThreadingTCPServer((args.host, args.port), handler) as httpd:
            print(f"[serve_gguf] Serving {args.dir} on http://{args.host}:{args.port}", flush=True)
            httpd.serve_forever()
