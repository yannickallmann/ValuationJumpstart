# AI notice: Created with the assistance of Claude Code (Anthropic).
# Reviewed and adapted by the project team.
"""
data_update.py - the "Data" box at the bottom of the sidebar: how old the data
is, and a button that downloads new data from Yahoo Finance, SEC EDGAR and FRED.

The download is our data pipeline (data_pipeline/update.py). It takes about
half an hour (most companies still fresh in the download cache; the analyst
estimates take most of it) up to about 2 hours (everything downloaded again).
That is far too long to wait inside
one click of a Streamlit button, so we start it as a SEPARATE Python process:

    python -m data_pipeline.update [--force-refresh]

The app keeps working with the old data in the meantime. The pipeline only
replaces data/current at the very end, and only if all checks pass, so a
failed update never breaks the app. Its console output goes to
data/logs/app_update_console.txt, which the box shows.

At its end the pipeline also updates the economic growth (IMF, data_pipeline/gdp.py)
and the analyst consensus (data_pipeline/analysts.py, about 20-30 minutes).

When the process has finished, we forget everything the app has loaded
(st.cache_data.clear() and the data of the peer model), so the next page uses
the new data. The ML models are NOT retrained (that is
python -m ml.train_all, see docs/ml_learning_log.md).
"""

import json
import subprocess
import sys
from datetime import datetime

import streamlit as st

import config
from ml import relative_features
from ui.style import group_title, hint

METADATA_FILE = config.PROJECT_ROOT / "data" / "current" / "metadata.json"
CONSOLE_FILE = config.PROJECT_ROOT / "data" / "logs" / "app_update_console.txt"

# The running update. It lives here (not in st.session_state) so that it is the
# same for every browser tab and survives the reruns of the app; it is only
# forgotten when the Streamlit server stops.
running_update = {"process": None, "started": None, "caches_cleared": False}


def data_date():
    """When the current data was downloaded, e.g. '7 Nov 2026' (or 'unknown')."""
    if not METADATA_FILE.exists():
        return "unknown"
    with open(METADATA_FILE, encoding="utf-8") as file:
        created_at = json.load(file).get("created_at")
    if not created_at:
        return "unknown"
    created = datetime.fromisoformat(created_at)
    return f"{created.day} {created.strftime('%b %Y')}"


def last_console_lines(count):
    """The last lines the update printed (empty text if there are none yet)."""
    if not CONSOLE_FILE.exists():
        return ""
    with open(CONSOLE_FILE, encoding="utf-8", errors="replace") as file:
        lines = [line.rstrip() for line in file if line.strip()]
    return "\n".join(lines[-count:])


def start_update(force_refresh):
    """Button: start the data pipeline in its own process."""
    command = [sys.executable, "-m", "data_pipeline.update"]
    if force_refresh:
        command.append("--force-refresh")
    CONSOLE_FILE.parent.mkdir(parents=True, exist_ok=True)
    console = open(CONSOLE_FILE, "w", encoding="utf-8")
    running_update["process"] = subprocess.Popen(command, cwd=config.PROJECT_ROOT, stdout=console,
                                                 stderr=subprocess.STDOUT)
    running_update["started"] = datetime.now()
    running_update["caches_cleared"] = False


def forget_update():
    """Button "OK" after a finished update: show the start button again."""
    running_update["process"] = None


def show_data_update():
    """The Data box in the sidebar (call it inside `with st.sidebar:`)."""
    group_title("Data")
    hint(f"Our data is from {data_date()}.")
    process = running_update["process"]

    # 1. No update running: explain and offer to start one.
    if process is None:
        with st.expander("Update the data"):
            st.caption("We download the newest figures from Yahoo Finance, SEC EDGAR (US annual reports) "
                       "and FRED (interest rates), the economic growth from the IMF and the analyst "
                       "consensus. It takes about half an hour. You can keep using the app meanwhile; the "
                       "new data is used once the download is done and checked.")
            force_refresh = st.checkbox("Download all companies again",
                                        help="Without this, companies downloaded in the last few days are "
                                             "taken from our download cache, which is much faster. With "
                                             "it, the update takes about 2 hours.")
            st.button("Start the update", on_click=start_update, args=(force_refresh,), width="stretch")
        return

    # 2. Still running.
    started = running_update["started"].strftime("%H:%M")
    if process.poll() is None:
        st.info(f"Update running since {started}.")
        last_line = last_console_lines(1)
        if last_line:
            st.caption(last_line[:200])
        st.button("Check progress", width="stretch")      # a click simply runs the app again
        return

    # 3. Finished. Forget the old data once, so every page loads the new one.
    if process.returncode == 0:
        if not running_update["caches_cleared"]:
            st.cache_data.clear()
            relative_features.clear_context()
            running_update["caches_cleared"] = True
        st.success("The update is done. The app now uses the new data.")
    else:
        st.error("The update failed, so we kept the old data. The last lines of the update:")
        st.code(last_console_lines(6), language=None)
    st.button("OK", on_click=forget_update, width="stretch")
