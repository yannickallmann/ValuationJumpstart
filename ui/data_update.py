# AI notice: Created with the assistance of Claude Code (Anthropic).
# Reviewed and adapted by the project team.
"""
data_update.py - the Data box at the very bottom of the sidebar: how old the data
is, and a small "Update" menu that downloads new data from Yahoo Finance,
SEC EDGAR and FRED.

HOW TO READ THIS FILE
show_data_update() draws the box. It has three states:
    1. no update running: "Data as of 23 Nov 2026" (the mouse over it names our
       data sources, SOURCES) and the "Update" menu,
    2. an update is running: since when, and its last line of output,
    3. the update has finished: done (or failed), and an "OK" button.

The download is our data pipeline (data_pipeline/update.py). The user picks
one of two kinds (the times are those of our own runs, see docs/data_pipeline.md):

    Partial update   python -m data_pipeline.update
                     companies downloaded in the last 7 days come from the
                     download cache; about 1 hour (up to 1.5 hours), of which
                     about 25 minutes are the analyst estimates (IMF growth
                     and analyst consensus run at the end of every update)
    Full update      python -m data_pipeline.update --force-refresh
                     everything is downloaded again; 4 to 6 hours, and Yahoo
                     may block us so that it has to be started again

That is far too long to wait inside one click of a Streamlit button, so we
start it as a SEPARATE Python process. The app keeps working with the old
data in the meantime. The pipeline only replaces data/current at the very
end, and only if all checks pass, so a failed update never breaks the app.
Its console output goes to data/logs/app_update_console.txt, which the box shows.

When the process has finished, we forget everything the app has loaded
(st.cache_data.clear() and the data of the peer model), so the next page uses
the new data. The ML models are NOT retrained (that is
python -m ml.train_all, see docs/process_and_learnings.md).
"""

import json
import subprocess
import sys
from datetime import datetime

import streamlit as st

import config
from ml import relative_features
from ui.style import hint

METADATA_FILE = config.PROJECT_ROOT / "data" / "current" / "metadata.json"
CONSOLE_FILE = config.PROJECT_ROOT / "data" / "logs" / "app_update_console.txt"

# The running update. It lives here (not in st.session_state) so that it is the
# same for every browser tab and survives the reruns of the app; it is only
# forgotten when the Streamlit server stops.
running_update = {"process": None, "started": None, "full": False, "caches_cleared": False}

# The two kinds of update and one short line each (the times of our own runs).
PARTIAL = "Partial update"
FULL = "Full update"
UPDATE_TIMES = ["Reuses the downloads of the last 7 days. About 1 hour (up to 1.5 hours).",
                "Downloads everything again. 4 to 6 hours."]

# Where the data comes from (the files in data_pipeline/). Shown when the mouse
# is over "Data as of ...", so the pages themselves need not name the sources.
SOURCES = ("Where our data comes from: "
           "Yahoo Finance (share prices, financials, company descriptions, analyst consensus, "
           "currency rates), "
           "SEC EDGAR (long annual history of US companies), "
           "FRED (10-year government bond yields), "
           "IMF World Economic Outlook via DBnomics (GDP growth and inflation), "
           "Wikipedia (members of the stock indices).")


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


def start_update(kind):
    """Button "Start": start the data pipeline in its own process."""
    command = [sys.executable, "-m", "data_pipeline.update"]
    if kind == FULL:
        command.append("--force-refresh")
    CONSOLE_FILE.parent.mkdir(parents=True, exist_ok=True)
    console = open(CONSOLE_FILE, "w", encoding="utf-8")
    running_update["process"] = subprocess.Popen(command, cwd=config.PROJECT_ROOT, stdout=console,
                                                 stderr=subprocess.STDOUT)
    running_update["started"] = datetime.now()
    running_update["full"] = kind == FULL
    running_update["caches_cleared"] = False


def forget_update():
    """Button "OK" after a finished update: show the start button again."""
    running_update["process"] = None


def show_data_date():
    """The grey line "Data as of 23 Nov 2026". The mouse over it shows SOURCES
    (the HTML attribute "title" is the browser's own small tooltip).
    width="content": only as wide as the text, so "Update" fits next to it on the same line."""
    st.markdown(f'<p class="abv-hint" title="{SOURCES}">Data as of {data_date()}</p>',
                unsafe_allow_html=True, width="content")


def show_data_update():
    """The Data box in the sidebar (call it inside `with st.sidebar:`)."""
    process = running_update["process"]

    # 1. No update running: the date of the data and the small "Update" menu.
    if process is None:
        # One line: the date on the left, the menu right next to it. Both are 32 px
        # high (CSS in ui/style.py), so they sit exactly on the same line.
        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
            show_data_date()
            with st.popover("Update", type="tertiary"):
                kind = st.radio("What do we download?", [PARTIAL, FULL], captions=UPDATE_TIMES)
                st.caption("You can keep using the app. We switch to the new data once it is checked.")
                st.button("Start", type="primary", on_click=start_update, args=(kind,), width="stretch")
        return

    # 2. Still running: since when, and the last line the update printed.
    kind = PARTIAL
    if running_update["full"]:
        kind = FULL
    started = running_update["started"].strftime("%H:%M")
    if process.poll() is None:
        hint(f"{kind} running since {started}")
        last_line = last_console_lines(1)
        if last_line:
            st.caption(last_line[:120])
        st.button("Check progress", type="tertiary")      # a click simply runs the app again
        return

    # 3. Finished. Forget the old data once, so every page loads the new one.
    if process.returncode == 0:
        if not running_update["caches_cleared"]:
            st.cache_data.clear()
            relative_features.clear_context()
            running_update["caches_cleared"] = True
        show_data_date()
        st.success("Update done. We now use the new data.")
    else:
        show_data_date()
        st.error("The update failed, so we kept the old data.")
        with st.expander("Last lines of the update"):
            st.code(last_console_lines(6), language=None)
    st.button("OK", on_click=forget_update, width="stretch")
