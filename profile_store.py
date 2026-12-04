"""Where the app keeps a visitor's ratings, watchlist and streaming settings.

* "file": one JSON file (data/user_profile.json). Right for running the app on
  your own computer.
* "browser": each visitor's own browser (localStorage), so on the public app
  every visitor has a private profile that survives restarts and redeploys.

Pick with PROFILE_STORAGE=file|browser in the environment or Streamlit
secrets. Without it, the app uses "browser" on Streamlit Community Cloud and
"file" everywhere else.
"""

from __future__ import annotations

import os

import streamlit as st

from features import Profile

STORAGE_KEY = "movie-recommendation-profile"

# Runs in the visitor's browser. Python asks once per session for the saved
# profile ("need_load"); after that every run hands over the current profile
# to save. Both directions are no-ops if the browser blocks localStorage.
_JS = """
export default function (component) {
  const { data, setStateValue } = component;
  if (!data) return;
  let stored = "";
  try {
    if (data.need_load) {
      stored = window.localStorage.getItem(data.key) || "";
    } else if (typeof data.save === "string") {
      window.localStorage.setItem(data.key, data.save);
    }
  } catch (e) {
    stored = "";
  }
  if (data.need_load) setStateValue("loaded", stored);
}
"""

_store = st.components.v2.component("movie_profile_store", js=_JS)


def _secret(name):
    try:
        return st.secrets.get(name)
    except Exception:  # no secrets file at all
        return None


def on_community_cloud():
    # Streamlit Community Cloud runs apps as the "appuser" account.
    return os.getenv("HOME") == "/home/appuser" or os.getenv("USER") == "appuser"


def storage_mode():
    mode = (os.getenv("PROFILE_STORAGE") or _secret("PROFILE_STORAGE") or "").strip().lower()
    if mode in ("file", "browser"):
        return mode
    return "browser" if on_community_cloud() else "file"


@st.cache_resource
def _file_profile():
    return Profile()


def _noop():
    pass


def get_profile():
    """The current visitor's profile. Call once, near the top of the script."""
    if storage_mode() == "file":
        return _file_profile()

    ss = st.session_state
    if "browser_profile" not in ss:
        ss.browser_profile = Profile(path=None, on_save=lambda _json: None)
        ss.browser_profile_loaded = False
    profile = ss.browser_profile
    result = _store(
        key="profile_store",
        data={"key": STORAGE_KEY, "need_load": not ss.browser_profile_loaded,
              "save": profile.to_json() if ss.browser_profile_loaded else None},
        default={"loaded": None},
        on_loaded_change=_noop,
        height=0,
    )
    if not ss.browser_profile_loaded and result.loaded is not None:
        # Keep anything rated in the moment before the browser answered.
        early = (dict(profile.ratings), dict(profile.watchlist), dict(profile.settings))
        profile.load_json(result.loaded)
        profile.ratings.update(early[0])
        profile.watchlist.update(early[1])
        profile.settings.update(early[2])
        ss.browser_profile_loaded = True
        if any(early):
            st.rerun()  # hand the merged profile to the browser
    return profile


def where_saved(profile):
    if profile.path is not None and profile.on_save is None:
        return f"Saved on this computer in `{profile.path}`."
    return ("Saved in this browser only, so it's private to you. Download a backup to keep it "
            "or move it to another device.")
