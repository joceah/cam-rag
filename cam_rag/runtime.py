"""Shared process options for Windows command-line helpers."""

import os
import subprocess


def hidden_process_options():
    """Use for every background subprocess so Windows never opens a console."""
    if os.name != "nt":
        return {}
    startup = subprocess.STARTUPINFO()
    startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startup.wShowWindow = subprocess.SW_HIDE
    return {"creationflags": subprocess.CREATE_NO_WINDOW, "startupinfo": startup}
