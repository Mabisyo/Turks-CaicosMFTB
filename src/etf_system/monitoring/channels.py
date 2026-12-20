"""Alert notification channels (Telegram, Discord, email, console).

Channels are transport-only: credentials are read from environment variables
named in ``monitoring.yaml``; a channel whose credentials are absent reports
``sent=False`` with ``error='not configured'`` and the monitor moves on to the
next channel in order.  HTTP and SMTP clients are injectable for offline tests.
"""

from __future__ import annotations

import json
import os
import smtplib
import urllib.error
import urllib.request
from dataclasses import dataclass
from email.message import EmailMessage
from typing import Any, Callable, Mapping


@dataclass
class ChannelResult:
    sent: bool
    channel: str
    error: str = ""


class Channel:
    name = "channel"

    def send(self, subject: str, text: str) -> ChannelResult:  # pragma: no cover - interface
        raise NotImplementedError

    def configured(self) -> bool:
        return True


def _default_http_post(url: str, payload: Mapping[str, Any], timeout: float = 10.0) -> tuple[int, str]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # nosec - fixed vendor endpoints
            body = resp.read().decode("utf-8", errors="replace")
            return int(resp.status), body
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
        return int(exc.code), body


class ConsoleChannel(Channel):
    name = "console"

    def __init__(self, sink: list[str] | None = None, *, stream_print: bool = False):
        self.sink = sink if sink is not None else []
        self.stream_print = stream_print

    def send(self, subject: str, text: str) -> ChannelResult:
        line = f"[{subject}] {text}"
        self.sink.append(line)
        if self.stream_print:
            print(line)
        return ChannelResult(True, self.name)


class HttpChannel(Channel):
    """Shared implementation for JSON webhook channels."""

    def __init__(self, cfg: Mapping[str, Any], *, post: Callable[..., tuple[int, str]] | None = None):
        self.cfg = cfg
        self.post = post or _default_http_post

    def _post(self, url: str, payload: Mapping[str, Any], timeout: float) -> ChannelResult:
        try:
            status, body = self.post(url, payload, timeout)
        except Exception as exc:
            return ChannelResult(False, self.name, f"{type(exc).__name__}: {exc}")
        if 200 <= int(status) < 300:
            return ChannelResult(True, self.name)
        return ChannelResult(False, self.name, f"HTTP {status}: {str(body)[:200]}")


class TelegramChannel(HttpChannel):
    name = "telegram"

    def __init__(self, cfg: Mapping[str, Any], *, post=None):
        super().__init__(cfg, post=post)
        tcfg = dict((cfg.get("monitoring", {}) or {}).get("telegram", {}) or {})
        self.token = os.environ.get(str(tcfg.get("bot_token_env", "TELEGRAM_BOT_TOKEN")), "")
        self.chat_id = os.environ.get(str(tcfg.get("chat_id_env", "TELEGRAM_CHAT_ID")), "")
        self.timeout = float(tcfg.get("timeout_sec", 10.0))

    def configured(self) -> bool:
        return bool(self.token and self.chat_id)

    def send(self, subject: str, text: str) -> ChannelResult:
        if not self.configured():
            return ChannelResult(False, self.name, "not configured")
        url = f"https://api.telegram.org/bot{self.token}/sendMessage"
        payload = {"chat_id": self.chat_id, "text": f"{subject}\n{text}"[:4096], "disable_web_page_preview": True}
        return self._post(url, payload, self.timeout)


class DiscordChannel(HttpChannel):
    name = "discord"

    def __init__(self, cfg: Mapping[str, Any], *, post=None):
        super().__init__(cfg, post=post)
        dcfg = dict((cfg.get("monitoring", {}) or {}).get("discord", {}) or {})
        self.webhook = os.environ.get(str(dcfg.get("webhook_url_env", "DISCORD_WEBHOOK_URL")), "")
        self.timeout = float(dcfg.get("timeout_sec", 10.0))

    def configured(self) -> bool:
        return bool(self.webhook)

    def send(self, subject: str, text: str) -> ChannelResult:
        if not self.configured():
            return ChannelResult(False, self.name, "not configured")
        return self._post(self.webhook, {"content": f"**{subject}**\n{text}"[:2000]}, self.timeout)


class EmailChannel(Channel):
    name = "email"

    def __init__(self, cfg: Mapping[str, Any], *, smtp_factory: Callable[..., Any] | None = None):
        self.cfg = cfg
        ecfg = dict((cfg.get("monitoring", {}) or {}).get("email", {}) or {})
        self.host = os.environ.get(str(ecfg.get("smtp_host_env", "SMTP_HOST")), "")
        self.port = int(os.environ.get(str(ecfg.get("smtp_port_env", "SMTP_PORT")), "587") or 587)
        self.username = os.environ.get(str(ecfg.get("username_env", "SMTP_USERNAME")), "")
        self.password = os.environ.get(str(ecfg.get("password_env", "SMTP_PASSWORD")), "")
        self.sender = os.environ.get(str(ecfg.get("from_env", "ALERT_EMAIL_FROM")), "")
        self.to = os.environ.get(str(ecfg.get("to_env", "ALERT_EMAIL_TO")), "")
        if smtp_factory is None:
            smtp_factory = lambda host, port: smtplib.SMTP(host, port, timeout=10)  # noqa: E731
        self.smtp_factory = smtp_factory

    def configured(self) -> bool:
        return bool(self.host and self.sender and self.to)

    def send(self, subject: str, text: str) -> ChannelResult:
        if not self.configured():
            return ChannelResult(False, self.name, "not configured")
        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = self.sender
        msg["To"] = self.to
        msg.set_content(text)
        try:
            smtp = self.smtp_factory(self.host, self.port)
            try:
                if self.username and hasattr(smtp, "starttls"):
                    try:
                        smtp.starttls()
                    except Exception:
                        pass
                if self.username and self.password:
                    smtp.login(self.username, self.password)
                smtp.send_message(msg)
            finally:
                if hasattr(smtp, "quit"):
                    smtp.quit()
        except Exception as exc:
            return ChannelResult(False, self.name, f"{type(exc).__name__}: {exc}")
        return ChannelResult(True, self.name)


def build_channels(cfg: Mapping[str, Any], *, post=None, smtp_factory=None,
                   console_sink: list[str] | None = None) -> list[Channel]:
    """Channels in configured order; unknown names are skipped."""
    mcfg = cfg.get("monitoring", {}) or {}
    order = list(mcfg.get("channels") or ["console"])
    out: list[Channel] = []
    for name in order:
        key = str(name).strip().lower()
        if key == "telegram":
            out.append(TelegramChannel(cfg, post=post))
        elif key == "discord":
            out.append(DiscordChannel(cfg, post=post))
        elif key == "email":
            out.append(EmailChannel(cfg, smtp_factory=smtp_factory))
        elif key == "console":
            out.append(ConsoleChannel(console_sink))
    return out


def dispatch(channels: list[Channel], subject: str, text: str) -> tuple[bool, str, str]:
    """Try channels in order; use the next when one is unconfigured or fails.

    Returns ``(sent, channel_name, error)``.
    """
    errors: list[str] = []
    for ch in channels:
        if not ch.configured():
            errors.append(f"{ch.name}: not configured")
            continue
        res = ch.send(subject, text)
        if res.sent:
            return True, res.channel, ""
        errors.append(f"{ch.name}: {res.error}")
    channel = channels[-1].name if channels else "none"
    return False, channel, "; ".join(errors) or "no channels configured"


__all__ = [
    "ChannelResult", "Channel", "ConsoleChannel", "TelegramChannel", "DiscordChannel",
    "EmailChannel", "build_channels", "dispatch",
]
