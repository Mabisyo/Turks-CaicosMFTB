"""Alerting, summaries, stagnation and performance-decay monitoring."""

from .alerts import MonitoringSystem
from .channels import (
    Channel, ChannelResult, ConsoleChannel, DiscordChannel, EmailChannel, TelegramChannel,
    build_channels, dispatch,
)

__all__ = [
    "MonitoringSystem", "Channel", "ChannelResult", "ConsoleChannel", "DiscordChannel",
    "EmailChannel", "TelegramChannel", "build_channels", "dispatch",
]
