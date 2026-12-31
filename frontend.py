"""5SIX Shot Tracker - Streamlit frontend.

This file is the user interface for the 5SIX Shot Tracker jump-shot
analysis app. It uses the existing backend modules without changing them:

* inspectvideo.inspect_video(video_path) -> {"fps": ..., "frames": ...}
* pose_tracker.track_pose(video_path, shooting_hand, model_path=..., on_frame=...)
  -> (frames_out, output_path)
* grading_module.grade_frame(frame, shooting_hand) and its target constants

Only this file may be changed. All analysis logic stays in the backend.
"""

from __future__ import annotations

import html
import math
import shutil
import statistics
import tempfile
import threading
import time
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
LOGO_PATH = APP_DIR / "5six.logo.png"
MODEL_FILENAME = "pose_landmarker_lite.task"

try:
    from grading_module import (
        ELBOW_TARGET_HIGH,
        ELBOW_TARGET_LOW,
        KNEE_TARGET_HIGH,
        KNEE_TARGET_LOW,
    )
    from inspectvideo import inspect_video
    from pose_tracker import track_pose
except Exception as exc:  # Backend files or their dependencies are missing.
    BACKEND_IMPORT_ERROR = exc
else:
    BACKEND_IMPORT_ERROR = None

ANALYSIS_LOCK = threading.Lock()
ALLOWED_EXTENSIONS = ["mp4", "mov", "m4v", "avi", "mkv", "webm"]
SESSION_DATA_KEYS = (
    "session_dir",
    "upload_path",
    "annotated_path",
    "results",
    "upload_name",
    "upload_size",
    "upload_signature",
)
NAV_ANALYZE = "Analyze shot"
NAV_HOW = "How it works"
NAV_PRIVACY = "Privacy & data"

CSS = """<style>
:root{
  --bg:#070b14; --panel:rgba(15,23,38,.74); --border:rgba(148,163,184,.16);
  --text:#edf2f9; --muted:#93a3ba; --accent:#ff6a2b; --accent-2:#ff8c42; --gold:#ffc247;
  --good:#3ddc97; --warn:#ffb020; --bad:#ff5a5f; --blue:#4cc9f0;
}
html, body, .stApp{ font-family:"Inter","Segoe UI",system-ui,-apple-system,sans-serif; }
.stApp{ background:radial-gradient(1100px 560px at 12% -10%, rgba(255,106,43,.16), transparent 60%),radial-gradient(900px 520px at 100% 0%, rgba(76,201,240,.10), transparent 55%),var(--bg); color:var(--text); }
[data-testid="stHeader"]{ background:transparent; }
.block-container{ padding-top:1.6rem; padding-bottom:3rem; max-width:1180px; }
[data-testid="stSidebar"]{ background:linear-gradient(180deg,#0b1322,#070c17); border-right:1px solid var(--border); }
p, li, label, .stMarkdown{ color:var(--text); }
h1,h2,h3,h4,h5{ color:var(--text); letter-spacing:-.01em; }
a{ color:var(--blue); }

/* Hero */
.hero{ display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:1rem; padding:1.4rem 1.6rem; margin-bottom:1.2rem; border:1px solid var(--border); border-radius:22px; background:linear-gradient(135deg, rgba(255,106,43,.16), rgba(15,23,38,.85) 45%, rgba(15,23,38,.9)); box-shadow:0 24px 60px -36px rgba(0,0,0,.9); }
.brand-row{ display:flex; align-items:center; gap:1rem; }
.brand-mark{ font-weight:900; font-size:2.1rem; line-height:1; padding:.55rem .8rem; border-radius:16px; background:linear-gradient(135deg,#ff7a3d,#ff5a1f); color:#fff; letter-spacing:-.04em; box-shadow:0 12px 30px -14px rgba(255,106,43,.9); }
.brand-mark span{ color:#1b0e06; }
.brand-name{ font-weight:800; font-size:1.15rem; letter-spacing:.16em; }
.brand-tag{ color:var(--muted); font-size:.92rem; margin-top:.15rem; }
.hero-pills{ display:flex; flex-wrap:wrap; gap:.5rem; }
.pill{ font-size:.78rem; padding:.38rem .7rem; border-radius:999px; border:1px solid var(--border); background:rgba(148,163,184,.08); color:#cbd6e6; }

/* Headings and text */
.eyebrow{ font-size:.72rem; font-weight:700; letter-spacing:.16em; text-transform:uppercase; color:var(--accent-2); margin-bottom:.2rem; }
.section-title{ font-size:1.12rem; font-weight:700; margin-bottom:.25rem; }
.section-heading{ font-size:1.35rem; font-weight:800; margin:1.6rem 0 .7rem; letter-spacing:-.02em; }
.muted-text{ color:var(--muted); font-size:.9rem; line-height:1.5; }
.unit{ font-size:.7rem; color:var(--muted); font-weight:600; margin-left:2px; }

/* Bordered Streamlit containers become cards */
[data-testid="stVerticalBlockBorderWrapper"]{ background:var(--panel); border-color:var(--border) !important; border-radius:18px; }
[data-testid="stExpander"]{ border:1px solid var(--border); border-radius:14px; background:rgba(15,23,38,.6); }
[data-testid="stCaptionContainer"]{ color:var(--muted); }

/* Buttons */
.stButton > button, .stDownloadButton > button{ border-radius:12px; font-weight:650; border:1px solid var(--border); background:rgba(148,163,184,.10); color:var(--text); transition:all .15s ease; }
.stButton > button:hover, .stDownloadButton > button:hover{ border-color:var(--accent); color:#fff; }
.stButton > button[kind="primary"], .stButton > button[data-testid="stBaseButton-primary"]{ background:linear-gradient(135deg,#ff7a3d,#ff5a1f); border:none; color:#fff; box-shadow:0 14px 30px -16px rgba(255,106,43,.95); }
.stButton > button:disabled{ opacity:.45; }

/* Sidebar */
.side-brand{ font-size:1.5rem; font-weight:900; letter-spacing:-.02em; }
.side-brand span{ color:var(--accent); }
.side-brand em{ font-style:normal; font-size:.72rem; letter-spacing:.18em; color:var(--muted); display:block; margin-top:.2rem; }
.side-caption{ color:var(--muted); font-size:.82rem; margin:.1rem 0 .9rem; }
[data-testid="stSidebar"] [role="radiogroup"]{ gap:.2rem; }
[data-testid="stSidebar"] [role="radiogroup"] label{ padding:.45rem .6rem; border-radius:10px; border:1px solid transparent; width:100%; }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){ background:rgba(255,106,43,.14); border-color:rgba(255,106,43,.4); }
.side-card{ background:rgba(148,163,184,.07); border:1px solid var(--border); border-radius:14px; padding:.85rem .9rem; margin-top:.4rem; }
.side-card-title{ font-size:.72rem; letter-spacing:.14em; text-transform:uppercase; color:var(--muted); font-weight:700; margin-bottom:.3rem; }
.side-card-text{ font-size:.85rem; color:#d7e0ec; line-height:1.45; }
.side-divider{ height:1px; background:var(--border); margin:1rem 0; }

/* Uploader */
[data-testid="stFileUploaderDropzone"]{ background:rgba(7,11,20,.55); border:1.5px dashed rgba(255,106,43,.45); border-radius:14px; padding:1.1rem; }
[data-testid="stFileUploaderDropzone"]:hover{ border-color:var(--accent); }
[data-testid="stFileUploaderDropzone"] span, [data-testid="stFileUploaderDropzone"] small{ color:var(--muted) !important; }
[data-testid="stFileUploaderDropzone"] button{ background:rgba(255,106,43,.16); border:1px solid rgba(255,106,43,.5); color:#ffd9c4; border-radius:10px; }
.file-chip{ display:flex; align-items:center; gap:.7rem; margin-top:.75rem; padding:.7rem .85rem; border:1px solid var(--border); border-radius:12px; background:rgba(76,201,240,.07); }
.file-dot{ width:10px; height:10px; border-radius:50%; background:var(--good); box-shadow:0 0 0 4px rgba(61,220,151,.15); flex:none; }
.file-name{ font-weight:650; font-size:.92rem; word-break:break-all; }

/* Results */
.result-banner{ display:flex; flex-wrap:wrap; gap:1.4rem; align-items:center; padding:1.3rem 1.5rem; border:1px solid var(--border); border-radius:20px; background:linear-gradient(135deg, rgba(15,23,38,.95), rgba(18,29,49,.85)); margin-bottom:1rem; }
.ring-wrap{ display:flex; flex-direction:column; align-items:center; gap:.35rem; flex:none; }
.ring-caption{ font-size:.72rem; letter-spacing:.12em; text-transform:uppercase; color:var(--muted); font-weight:700; }
.ring-empty{ width:150px; height:150px; border-radius:50%; border:12px solid rgba(148,163,184,.18); display:flex; align-items:center; justify-content:center; color:var(--muted); font-size:.85rem; text-align:center; }
.banner-body{ flex:1 1 320px; min-width:260px; }
.verdict{ display:inline-block; padding:.28rem .7rem; border-radius:999px; font-size:.76rem; font-weight:700; letter-spacing:.04em; margin-bottom:.65rem; }
.verdict-good{ background:rgba(61,220,151,.14); color:var(--good); border:1px solid rgba(61,220,151,.35); }
.verdict-warn{ background:rgba(255,176,32,.14); color:var(--warn); border:1px solid rgba(255,176,32,.35); }
.verdict-bad{ background:rgba(255,90,95,.14); color:var(--bad); border:1px solid rgba(255,90,95,.35); }
.stat-grid{ display:grid; grid-template-columns:repeat(auto-fit,minmax(128px,1fr)); gap:.65rem; }
.tile{ border:1px solid var(--border); border-radius:12px; padding:.65rem .75rem; background:rgba(7,11,20,.45); }
.tile-label{ font-size:.68rem; letter-spacing:.1em; text-transform:uppercase; color:var(--muted); font-weight:700; }
.tile-value{ font-size:1.22rem; font-weight:800; margin-top:.15rem; }
.tile-sub{ font-size:.76rem; color:var(--muted); margin-top:.1rem; }
.tile-value.good{ color:var(--good); } .tile-value.warn{ color:var(--warn); } .tile-value.bad{ color:var(--bad); } .tile-value.muted{ color:var(--muted); }
.angle-grid{ display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:.75rem; margin-bottom:1rem; }
.chart-wrap{ background:rgba(7,11,20,.45); border:1px solid var(--border); border-radius:14px; padding:.6rem .5rem .2rem; }

/* Notices */
.notice{ padding:.8rem 1rem; border-radius:12px; border:1px solid var(--border); font-size:.9rem; line-height:1.55; margin:.4rem 0 .8rem; }
.notice-info{ background:rgba(76,201,240,.08); border-color:rgba(76,201,240,.3); color:#d6f2fb; }
.notice-warn{ background:rgba(255,176,32,.08); border-color:rgba(255,176,32,.3); color:#ffe7bd; }
.notice-good{ background:rgba(61,220,151,.08); border-color:rgba(61,220,151,.3); color:#c9f7e3; }
.notice-bad{ background:rgba(255,90,95,.08); border-color:rgba(255,90,95,.32); color:#ffd3d4; }

/* Policy and steps */
.policy-card{ border:1px solid var(--border); border-radius:16px; padding:1.1rem 1.25rem; background:var(--panel); margin-bottom:.85rem; }
.policy-card h3{ font-size:1rem; margin:0 0 .45rem; font-weight:750; }
.policy-card p, .policy-card li{ color:#cfd9e6; font-size:.9rem; line-height:1.6; }
.policy-card ul{ margin:.35rem 0 0 1.15rem; padding:0; }
.policy-card code{ background:rgba(148,163,184,.14); padding:.05rem .3rem; border-radius:5px; font-size:.82rem; }
.policy-tag{ display:inline-block; font-size:.66rem; font-weight:700; letter-spacing:.08em; text-transform:uppercase; padding:.2rem .5rem; border-radius:6px; margin-left:.4rem; vertical-align:middle; }
.policy-tag.muted{ background:rgba(148,163,184,.14); color:var(--muted); }
.policy-tag.verified{ background:rgba(61,220,151,.14); color:var(--good); }
.policy-tag.unverified{ background:rgba(255,176,32,.14); color:var(--warn); }
.steps{ display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:.75rem; margin-bottom:1rem; }
.step{ border:1px solid var(--border); border-radius:14px; padding:.95rem 1rem; background:var(--panel); }
.step-num{ width:28px; height:28px; border-radius:9px; background:linear-gradient(135deg,#ff7a3d,#ff5a1f); color:#fff; font-weight:800; font-size:.85rem; display:flex; align-items:center; justify-content:center; margin-bottom:.55rem; }
.step-title{ font-weight:700; font-size:.95rem; margin-bottom:.25rem; }
.step-text{ color:var(--muted); font-size:.85rem; line-height:1.5; }
.empty-state{ border:1px dashed var(--border); border-radius:18px; padding:1.6rem; text-align:center; background:rgba(15,23,38,.45); margin-top:1.1rem; }
.empty-state-title{ font-weight:700; font-size:1.02rem; margin-bottom:.3rem; }
.app-footer{ margin-top:2.2rem; padding-top:1rem; border-top:1px solid var(--border); color:var(--muted); font-size:.8rem; display:flex; flex-wrap:wrap; gap:.5rem 1rem; justify-content:space-between; }
</style>"""


def init_session_state():
    defaults = {
        "nav": NAV_ANALYZE,
        "session_dir": None,
        "upload_path": None,
        "annotated_path": None,
        "results": None,
        "upload_name": None,
        "upload_size": None,
        "upload_signature": None,
        "uploader_nonce": 0,
        "delete_confirm": None,
        "delete_feedback": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def format_bytes(value):
    try:
        size = float(value or 0)
    except (TypeError, ValueError):
        return "0 B"
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024.0
    return "0 B"


def format_duration(seconds):
    if seconds is None:
        return "-"
    try:
        value = max(0.0, float(seconds))
    except (TypeError, ValueError):
        return "-"
    if value < 60:
        return f"{value:.1f} s"
    minutes = int(value // 60)
    return f"{minutes} min {value - minutes * 60:04.1f} s"


def safe_positive_float(value, default):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(number) or number <= 0:
        return default
    return number


def safe_int(value, default=0):
    try:
        number = int(float(value))
    except (TypeError, ValueError):
        return default
    return number if number > 0 else default


def safe_extension(filename):
    suffix = Path(filename or "").suffix.lower()
    if suffix.lstrip(".") in ALLOWED_EXTENSIONS:
        return suffix
    return ".mp4"


def upload_signature(upload):
    if upload is None:
        return None
    return "{}:{}:{}".format(
        getattr(upload, "name", "") or "",
        getattr(upload, "size", 0) or 0,
        getattr(upload, "file_id", "") or "",
    )


def resolve_model_path():
    for candidate in (APP_DIR / MODEL_FILENAME, Path.cwd() / MODEL_FILENAME):
        if candidate.is_file():
            return str(candidate)
    return None


def _is_within(path, root):
    try:
        Path(path).resolve().relative_to(Path(root).resolve())
        return True
    except (ValueError, OSError):
        return False


def _valid_session_root(raw):
    """Return the session folder only if it is one this frontend created."""
    if not raw:
        return None
    try:
        root = Path(raw).resolve()
        temp_root = Path(tempfile.gettempdir()).resolve()
    except OSError:
        return None
    if root.parent != temp_root or not root.name.startswith("5six_session_"):
        return None
    return root


# ---------------------------------------------------------------------------
# Session file handling and user data deletion
# ---------------------------------------------------------------------------


def _collect_session_targets():
    """List only the files inside this session's own temporary folder."""
    root = _valid_session_root(st.session_state.get("session_dir"))
    files = []
    if root is not None and root.is_dir():
        try:
            files = sorted(p for p in root.rglob("*") if p.is_file())
        except OSError:
            files = []
    for key in ("upload_path", "annotated_path"):
        raw = st.session_state.get(key)
        if not raw:
            continue
        path = Path(raw)
        if root is not None and _is_within(path, root) and path.is_file() and path not in files:
            files.append(path)
    return root, files


def _clear_session_data_state():
    for key in SESSION_DATA_KEYS:
        st.session_state.pop(key, None)
    nonce = safe_int(st.session_state.get("uploader_nonce"), 0)
    st.session_state["uploader_nonce"] = nonce + 1


def cleanup_failed_analysis():
    """Remove files from an analysis that raised an error."""
    root, files = _collect_session_targets()
    for path in files:
        try:
            path.unlink()
        except OSError:
            pass
    if root is not None and root.exists():
        shutil.rmtree(root, ignore_errors=True)
    _clear_session_data_state()


def perform_session_deletion():
    """Delete the uploaded video, annotated video and results of this session."""
    result = {
        "removed": [],
        "missing": [],
        "failed": [],
        "bytes_freed": 0,
        "state_cleared": False,
        "folder_removed": False,
    }
    root, files = _collect_session_targets()
    if root is not None:
        for path in files:
            name = path.name
            try:
                size = path.stat().st_size
            except FileNotFoundError:
                result["missing"].append(name)
                continue
            except OSError:
                size = 0
            try:
                path.unlink()
                result["removed"].append(name)
                result["bytes_freed"] += size
            except FileNotFoundError:
                result["missing"].append(name)
            except OSError as exc:
                result["failed"].append((name, str(exc)))
        if root.exists():
            try:
                shutil.rmtree(root)
                result["folder_removed"] = True
            except OSError as exc:
                result["failed"].append((root.name + "/", str(exc)))
        else:
            result["folder_removed"] = True
    _clear_session_data_state()
    result["state_cleared"] = True
    return result


def request_delete(source):
    st.session_state["delete_confirm"] = source
    st.session_state["delete_feedback"] = None


def cancel_delete():
    st.session_state["delete_confirm"] = None


def confirm_delete():
    source = st.session_state.get("delete_confirm")
    result = perform_session_deletion()
    result["source"] = source
    st.session_state["delete_confirm"] = None
    st.session_state["delete_feedback"] = result


def dismiss_delete_feedback():
    st.session_state["delete_feedback"] = None


def session_storage_status():
    _, files = _collect_session_targets()
    total = 0
    for path in files:
        try:
            total += path.stat().st_size
        except OSError:
            pass
    if files:
        count = len(files)
        word = "file" if count == 1 else "files"
        text = (
            f"<strong>{count}</strong> {word} &middot; <strong>{format_bytes(total)}</strong><br>"
            "Kept in a separate temporary folder for this session on the server."
        )
    else:
        text = "No files are stored for this session right now."
    return {"file_count": len(files), "total_bytes": total, "html_text": text}


def render_delete_feedback(source):
    feedback = st.session_state.get("delete_feedback")
    if not feedback or feedback.get("source") != source:
        return
    removed = feedback.get("removed", [])
    missing = feedback.get("missing", [])
    failed = feedback.get("failed", [])
    lines = []
    if removed:
        names = ", ".join("<code>" + html.escape(n) + "</code>" for n in removed)
        freed = format_bytes(feedback.get("bytes_freed", 0))
        lines.append(f"Removed {len(removed)} file(s) ({freed}): {names}.")
    if missing:
        names = ", ".join("<code>" + html.escape(n) + "</code>" for n in missing)
        lines.append("Already missing, nothing to remove: " + names + ".")
    if failed:
        items = "; ".join(
            "<code>" + html.escape(n) + "</code> - " + html.escape(err) for n, err in failed
        )
        lines.append("Could not remove: " + items + ".")
    if not removed and not missing and not failed:
        lines.append("No session files were found to delete.")
    if feedback.get("state_cleared"):
        lines.append("Session state was cleared, including the analysis results and the file selection.")
    lines.append(
        "Files were removed from this session's temporary folder. Copies may still exist "
        "in server memory, host logs or backups until the hosting provider removes them."
    )
    if failed:
        css = "notice-warn" if removed else "notice-bad"
    else:
        css = "notice-good"
    st.markdown(
        "<div class='notice " + css + "'>" + "<br>".join(lines) + "</div>",
        unsafe_allow_html=True,
    )
    st.button(
        "Dismiss",
        key="dismiss_delete_feedback_" + source,
        on_click=dismiss_delete_feedback,
    )


def render_delete_panel(source="sidebar"):
    status = session_storage_status()
    if source == "sidebar":
        st.markdown(
            '<div class="side-card"><div class="side-card-title">Your session data</div>'
            '<div class="side-card-text">' + status["html_text"] + "</div></div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            "<div class='notice notice-info'>" + status["html_text"] +
            " Only files inside this session's own temporary folder are deleted. "
            "Files that belong to other sessions or users are never touched.</div>",
            unsafe_allow_html=True,
        )
    if st.session_state.get("delete_confirm") == source:
        st.markdown(
            '<div class="notice notice-warn"><strong>Delete all data for this session?</strong><br>'
            "This removes your uploaded video and the annotated video from this session's "
            "temporary folder, and clears the analysis results and file selection. "
            "This cannot be undone inside the app.</div>",
            unsafe_allow_html=True,
        )
        if source == "sidebar":
            st.button("Yes, delete now", key="delete_confirm_yes_sidebar", type="primary",
                      use_container_width=True, on_click=confirm_delete)
            st.button("Cancel", key="delete_cancel_sidebar", use_container_width=True,
                      on_click=cancel_delete)
        else:
            col_yes, col_no = st.columns(2)
            col_yes.button("Yes, delete now", key="delete_confirm_yes_privacy", type="primary",
                           use_container_width=True, on_click=confirm_delete)
            col_no.button("Cancel", key="delete_cancel_privacy", use_container_width=True,
                          on_click=cancel_delete)
    else:
        st.button(
            "Delete my data",
            key="delete_request_" + source,
            use_container_width=True,
            on_click=request_delete,
            args=(source,),
            help="Remove this session's uploaded video, annotated video and analysis results.",
        )
    render_delete_feedback(source)


# ---------------------------------------------------------------------------
# Scoring, summary and chart builders
# ---------------------------------------------------------------------------


def score_color(score):
    if score >= 85:
        return "#3ddc97"
    if score >= 70:
        return "#ffc247"
    if score >= 50:
        return "#ff8c42"
    return "#ff5a5f"


def score_verdict(score):
    if score >= 85:
        return "Strong form", "verdict-good"
    if score >= 70:
        return "Good form", "verdict-warn"
    if score >= 50:
        return "Developing form", "verdict-warn"
    return "Needs work", "verdict-bad"


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def summarize_frames(frames, fps, clip_frames, shooting_hand):
    """Build summary statistics from the frames returned by track_pose."""
    fps_value = safe_positive_float(fps, 30.0)
    frames = frames or []
    total_frames = len(frames)
    elbow_key = "right_elbow_angle" if shooting_hand == "right" else "left_elbow_angle"
    grades = []
    elbow_values = []
    knee_values = []
    for frame in frames:
        frame = frame or {}
        grade = frame.get("grade")
        grades.append(float(grade) if _is_number(grade) else None)
        elbow = frame.get(elbow_key)
        if _is_number(elbow):
            elbow_values.append(float(elbow))
        knees = [float(frame[k]) for k in ("right_knee_angle", "left_knee_angle")
                 if _is_number(frame.get(k))]
        if knees:
            knee_values.append(sum(knees) / len(knees))
    numeric = [g for g in grades if g is not None]
    graded = len(numeric)
    average = statistics.fmean(numeric) if graded else None
    best_frame = worst_frame = None
    if graded:
        scored = [i for i, g in enumerate(grades) if g is not None]
        best_frame = max(scored, key=lambda i: grades[i])
        worst_frame = min(scored, key=lambda i: grades[i])
    std_dev = None
    if graded > 1:
        std_dev = statistics.pstdev(numeric)
    elif graded == 1:
        std_dev = 0.0
    summary = {
        "total_frames": total_frames,
        "graded_frames": graded,
        "coverage": (graded / total_frames) if total_frames else 0.0,
        "average_grade": average,
        "best_grade": grades[best_frame] if best_frame is not None else None,
        "best_frame": best_frame,
        "best_time": (best_frame / fps_value) if best_frame is not None else None,
        "worst_grade": grades[worst_frame] if worst_frame is not None else None,
        "worst_frame": worst_frame,
        "worst_time": (worst_frame / fps_value) if worst_frame is not None else None,
        "std_dev": std_dev,
        "avg_elbow": statistics.fmean(elbow_values) if elbow_values else None,
        "avg_knee": statistics.fmean(knee_values) if knee_values else None,
        "fps": fps_value,
        "duration": (total_frames / fps_value) if total_frames else None,
        "clip_frames": clip_frames,
        "shooting_hand": shooting_hand,
    }
    return summary, grades


def build_score_ring(score):
    clamped = min(100.0, max(0.0, float(score)))
    radius = 54.0
    circumference = 2.0 * math.pi * radius
    offset = circumference * (1.0 - clamped / 100.0)
    color = score_color(clamped)
    return (
        f'<svg viewBox="0 0 132 132" width="150" height="150" role="img" '
        f'aria-label="Average form score {clamped:.0f} out of 100">'
        f'<circle cx="66" cy="66" r="{radius:.0f}" fill="none" stroke="rgba(148,163,184,.18)" stroke-width="12"/>'
        f'<circle cx="66" cy="66" r="{radius:.0f}" fill="none" stroke="{color}" stroke-width="12" '
        f'stroke-linecap="round" stroke-dasharray="{circumference:.1f}" stroke-dashoffset="{offset:.1f}" '
        f'transform="rotate(-90 66 66)"/>'
        f'<text x="66" y="64" text-anchor="middle" fill="#edf2f9" font-size="30" font-weight="700">{clamped:.0f}</text>'
        f'<text x="66" y="86" text-anchor="middle" fill="#93a3ba" font-size="12">/ 100</text></svg>'
    )


def build_score_chart_svg(grades, fps=None):
    grades = list(grades or [])
    points = [g for g in grades if _is_number(g)]
    if not points:
        return ""
    fps_value = safe_positive_float(fps, 30.0)
    width, height = 820, 250
    left, right, top, bottom = 44, 14, 16, 30
    plot_w = width - left - right
    plot_h = height - top - bottom
    n = len(grades)

    def x_of(index):
        if n <= 1:
            return left + plot_w / 2.0
        return left + plot_w * index / (n - 1)

    def y_of(value):
        return top + plot_h * (1.0 - min(100.0, max(0.0, value)) / 100.0)

    parts = []
    for level in (0, 25, 50, 75, 100):
        y = y_of(level)
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width - right}" y2="{y:.1f}" stroke="rgba(148,163,184,.16)" stroke-width="1"/>')
        parts.append(f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" fill="#8194ad" font-size="11">{level}</text>')
    average = statistics.fmean(float(g) for g in points)
    avg_y = y_of(average)
    parts.append(f'<line x1="{left}" y1="{avg_y:.1f}" x2="{width - right}" y2="{avg_y:.1f}" stroke="#ffc247" stroke-width="1.5" stroke-dasharray="6 5" opacity=".85"/>')
    parts.append(f'<text x="{width - right - 4}" y="{avg_y - 6:.1f}" text-anchor="end" fill="#ffc247" font-size="11">Average {average:.0f}</text>')
    segments = []
    current = []
    for index, grade in enumerate(grades):
        if _is_number(grade):
            current.append((x_of(index), y_of(float(grade))))
        elif current:
            segments.append(current)
            current = []
    if current:
        segments.append(current)
    color = score_color(average)
    baseline = top + plot_h
    for segment in segments:
        if len(segment) == 1:
            x, y = segment[0]
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.5" fill="{color}"/>')
            continue
        line = " ".join(f"{x:.1f},{y:.1f}" for x, y in segment)
        area = f"{segment[0][0]:.1f},{baseline:.1f} " + line + f" {segment[-1][0]:.1f},{baseline:.1f}"
        parts.append(f'<polygon points="{area}" fill="{color}" opacity=".10"/>')
        parts.append(f'<polyline points="{line}" fill="none" stroke="{color}" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round"/>')
    label_indexes = sorted({0, n // 2, n - 1})
    for index in label_indexes:
        if index < 0 or index >= n:
            continue
        x = x_of(index)
        if n <= 1:
            anchor = "middle"
        elif index == 0:
            anchor = "start"
        elif index == n - 1:
            anchor = "end"
        else:
            anchor = "middle"
        label = f"{index / fps_value:.1f} s" if fps else f"frame {index}"
        parts.append(f'<text x="{x:.1f}" y="{height - 8}" text-anchor="{anchor}" fill="#8194ad" font-size="11">{label}</text>')
    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" '
        f'aria-label="Form score for each analysed frame">' + "".join(parts) + "</svg>"
    )


def _tile(label, value, sub="", value_class=""):
    cls = "tile-value " + value_class if value_class else "tile-value"
    sub_html = f'<div class="tile-sub">{sub}</div>' if sub else ""
    return (
        f'<div class="tile"><div class="tile-label">{label}</div>'
        f'<div class="{cls}">{value}</div>{sub_html}</div>'
    )


def build_score_banner(summary):
    average = summary.get("average_grade")
    if average is None:
        if summary.get("total_frames", 0) == 0:
            reason = "No frames could be read from this video file."
        else:
            reason = (
                "The tracker could not score any frame. This usually means the joints were not "
                "visible enough. The tracker needs shoulders, elbows, wrists, hips, knees and ankles "
                "with visibility of at least 0.5. Use one player, full body in frame, and good lighting."
            )
        return (
            '<div class="result-banner">'
            '<div class="ring-wrap"><div class="ring-empty">No score</div>'
            '<div class="ring-caption">Average form score</div></div>'
            '<div class="banner-body"><div class="verdict verdict-warn">No scoreable pose found</div>'
            f'<div class="muted-text">{reason}</div></div></div>'
        )
    verdict, verdict_class = score_verdict(average)
    tiles = []
    if summary.get("best_grade") is not None:
        tiles.append(_tile(
            "Best frame",
            f'{summary["best_grade"]:.0f}<span class="unit">/100</span>',
            f'at {summary["best_time"]:.1f} s',
            "good",
        ))
    if summary.get("worst_grade") is not None:
        tiles.append(_tile(
            "Lowest frame",
            f'{summary["worst_grade"]:.0f}<span class="unit">/100</span>',
            f'at {summary["worst_time"]:.1f} s',
        ))
    tiles.append(_tile(
        "Scored frames",
        f'{summary["graded_frames"]}<span class="unit">/ {summary["total_frames"]}</span>',
        f'{summary["coverage"] * 100:.0f}% of frames',
    ))
    if summary.get("std_dev") is not None:
        tiles.append(_tile("Consistency", f'&plusmn;{summary["std_dev"]:.1f}', "Score spread, lower is steadier"))
    if summary.get("duration") is not None:
        tiles.append(_tile("Clip length", format_duration(summary["duration"]), f'at {summary["fps"]:.1f} fps'))
    return (
        '<div class="result-banner">'
        f'<div class="ring-wrap">{build_score_ring(average)}'
        '<div class="ring-caption">Average form score</div></div>'
        '<div class="banner-body">'
        f'<div class="verdict {verdict_class}">{verdict}</div>'
        '<div class="stat-grid">' + "".join(tiles) + "</div></div></div>"
    )


def _angle_tile(label, value, low, high):
    if value is None:
        return _tile(label, "-", f"Target {low}&deg;-{high}&deg;", "muted")
    text = f"{value:.0f}&deg;"
    if value < low:
        return _tile(label, text, f"Below target ({low}&deg;-{high}&deg;)", "warn")
    if value > high:
        return _tile(label, text, f"Above target ({low}&deg;-{high}&deg;)", "warn")
    return _tile(label, text, f"In target range ({low}&deg;-{high}&deg;)", "good")


def build_angle_tiles(summary):
    hand = summary.get("shooting_hand", "right")
    hand_label = "right" if hand == "right" else "left"
    tiles = [
        _angle_tile(f"Shooting elbow ({hand_label})", summary.get("avg_elbow"), ELBOW_TARGET_LOW, ELBOW_TARGET_HIGH),
        _angle_tile("Knee angle (both legs)", summary.get("avg_knee"), KNEE_TARGET_LOW, KNEE_TARGET_HIGH),
    ]
    return '<div class="angle-grid">' + "".join(tiles) + "</div>"


def file_info_html(upload):
    name = html.escape(getattr(upload, "name", None) or "video")
    size = format_bytes(getattr(upload, "size", 0) or 0)
    kind = html.escape(getattr(upload, "type", None) or "video")
    return (
        '<div class="file-chip"><div class="file-dot"></div><div>'
        f'<div class="file-name">{name}</div>'
        f'<div class="muted-text">{size} &middot; {kind} &middot; Ready to analyze</div>'
        '</div></div>'
    )


def model_status_html():
    model_path = resolve_model_path()
    if model_path:
        return ('<div class="notice notice-good" style="margin:.6rem 0; font-size:.83rem">'
                'Pose model found: <code>' + html.escape(Path(model_path).name) + '</code></div>')
    return ('<div class="notice notice-warn" style="margin:.6rem 0; font-size:.83rem">'
            'Pose model file <code>' + MODEL_FILENAME + '</code> was not found next to '
            '<code>frontend.py</code>. Analysis is disabled until the model file is in the project folder.</div>')


# ---------------------------------------------------------------------------
# Analysis runner
# ---------------------------------------------------------------------------


def run_analysis(upload, shooting_hand):
    """Save the upload, run the backend tracker, and store the results."""
    if not ANALYSIS_LOCK.acquire(timeout=0.5):
        st.error("Another analysis is already running on this server. Wait for it to finish, then try again.")
        return
    status_placeholder = st.empty()
    progress_placeholder = st.empty()
    progress_bar = progress_placeholder.progress(0.0)
    started = time.time()
    try:
        signature = upload_signature(upload)
        extension = safe_extension(upload.name)
        model_path = resolve_model_path()
        if not model_path:
            raise RuntimeError("Pose model file " + MODEL_FILENAME + " was not found.")

        # Remove the files of an earlier analysis in this same session.
        old_root = _valid_session_root(st.session_state.get("session_dir"))
        if old_root is not None and old_root.is_dir():
            shutil.rmtree(old_root, ignore_errors=True)
        for key in SESSION_DATA_KEYS:
            st.session_state.pop(key, None)

        session_dir = Path(tempfile.mkdtemp(prefix="5six_session_"))
        upload_path = session_dir / ("source" + extension)
        st.session_state["session_dir"] = str(session_dir)
        status_placeholder.markdown("Saving the upload into this session's temporary folder...")
        upload.seek(0)
        with open(upload_path, "wb") as handle:
            shutil.copyfileobj(upload, handle)
        try:
            upload.seek(0)
        except Exception:
            pass
        st.session_state["upload_path"] = str(upload_path)
        st.session_state["upload_name"] = upload.name
        st.session_state["upload_size"] = upload.size

        status_placeholder.markdown("Reading video information...")
        clip_info = inspect_video(str(upload_path)) or {}
        fps = safe_positive_float(clip_info.get("fps"), 30.0)
        total_frames = safe_int(clip_info.get("frames"), 0)

        step = max(1, total_frames // 100) if total_frames > 0 else 30
        frame_counter = {"count": 0}

        def on_frame(_frame):
            frame_counter["count"] += 1
            count = frame_counter["count"]
            if count == 1 or count % step == 0 or (total_frames > 0 and count >= total_frames):
                if total_frames > 0:
                    progress_bar.progress(min(0.99, count / total_frames))
                    status_placeholder.markdown(
                        f"Tracking pose: frame {count:,} of about {total_frames:,}..."
                    )
                else:
                    status_placeholder.markdown(f"Tracking pose: frame {count:,}...")

        frames_out, output_path = track_pose(
            str(upload_path),
            shooting_hand,
            model_path=model_path,
            on_frame=on_frame,
        )

        status_placeholder.markdown("Saving the annotated video...")
        progress_bar.progress(1.0)
        annotated_target = session_dir / "annotated_video.mp4"
        annotated_ok = False
        video_note = None
        backend_output = Path(output_path)
        if not backend_output.is_absolute():
            backend_output = Path.cwd() / backend_output
        try:
            has_output = backend_output.is_file() and backend_output.stat().st_size > 0
        except OSError:
            has_output = False
        if not has_output:
            video_note = (
                "The backend did not produce an annotated video file. OpenCV in this "
                "environment may lack an H.264 (avc1) encoder. Frame scores and angles are still shown."
            )
        else:
            try:
                shutil.move(str(backend_output), str(annotated_target))
                annotated_ok = annotated_target.is_file() and annotated_target.stat().st_size > 0
            except OSError as exc:
                video_note = "The annotated video could not be moved into this session's folder: " + str(exc)
                try:
                    shutil.copy2(str(backend_output), str(annotated_target))
                    annotated_ok = True
                    try:
                        backend_output.unlink()
                    except OSError:
                        pass
                except OSError:
                    annotated_ok = False

        summary, grades = summarize_frames(frames_out or [], fps, total_frames, shooting_hand)
        summary["analysis_seconds"] = round(time.time() - started, 1)
        annotated_str = str(annotated_target) if annotated_ok else None
        st.session_state["upload_signature"] = signature
        st.session_state["annotated_path"] = annotated_str
        st.session_state["results"] = {
            "signature": signature,
            "upload_name": upload.name,
            "shooting_hand": shooting_hand,
            "summary": summary,
            "grades": grades,
            "video_note": video_note,
            "annotated_path": annotated_str,
        }
    except Exception as exc:
        message = str(exc).strip() or exc.__class__.__name__
        cleanup_failed_analysis()
        progress_placeholder.empty()
        status_placeholder.empty()
        st.error("Analysis failed: " + message)
        st.markdown(
            '<div class="notice notice-warn">Check that the file is a readable video, that '
            '<code>' + MODEL_FILENAME + '</code> is in the project folder, and that the backend '
            'requirements are installed (<code>opencv-python</code>, <code>mediapipe</code>, '
            '<code>numpy</code>). The error message above comes from the backend.</div>',
            unsafe_allow_html=True,
        )
        return
    finally:
        ANALYSIS_LOCK.release()
    progress_placeholder.empty()
    status_placeholder.empty()


# ---------------------------------------------------------------------------
# Analyze page and results
# ---------------------------------------------------------------------------


def render_analyze_page():
    left, right = st.columns([1.35, 1], gap="large")
    with left:
        with st.container(border=True):
            st.markdown(
                '<div class="eyebrow">Step 1</div><div class="section-title">Upload your shot</div>'
                '<div class="muted-text">Use a short clip with one player, full body in frame, '
                'and good lighting.</div>',
                unsafe_allow_html=True,
            )
            nonce = st.session_state.get("uploader_nonce", 0)
            upload = st.file_uploader(
                "Upload a jump-shot video",
                type=ALLOWED_EXTENSIONS,
                key=f"video_upload_{nonce}",
                help="Supported: MP4, MOV, M4V, AVI, MKV, WEBM.",
            )
            if upload is not None:
                st.markdown(file_info_html(upload), unsafe_allow_html=True)
    with right:
        with st.container(border=True):
            st.markdown(
                '<div class="eyebrow">Step 2</div><div class="section-title">Set up the analysis</div>',
                unsafe_allow_html=True,
            )
            hand_label = st.radio(
                "Shooting hand",
                ["Right hand", "Left hand"],
                horizontal=True,
                key="shooting_hand_label",
                help="Choose the hand that releases the shot. The elbow on that side is used in the elbow score.",
            )
            shooting_hand = "right" if hand_label == "Right hand" else "left"
            model_ready = resolve_model_path() is not None
            st.markdown(model_status_html(), unsafe_allow_html=True)
            analyze_clicked = st.button(
                "Analyze shot",
                type="primary",
                use_container_width=True,
                disabled=upload is None or not model_ready,
            )
            if upload is None:
                st.caption("Upload a video to start the analysis.")
    if analyze_clicked and upload is not None:
        run_analysis(upload, shooting_hand)
    render_results_area(upload)


def render_results_area(upload):
    results = st.session_state.get("results")
    if not results:
        st.markdown(
            '<div class="empty-state"><div class="empty-state-title">Your analysis will appear here</div>'
            '<div class="muted-text">Upload a jump-shot video, choose the shooting hand, and select '
            '<strong>Analyze shot</strong>. You will get an annotated video, an average form score, '
            'and elbow and knee angle checks.</div></div>',
            unsafe_allow_html=True,
        )
        return
    current_signature = upload_signature(upload) if upload is not None else None
    if current_signature != results.get("signature"):
        st.markdown(
            '<div class="notice notice-info">These results are from the last analyzed video in this '
            'session. Upload a video and select <strong>Analyze shot</strong> to run a new analysis.</div>',
            unsafe_allow_html=True,
        )
    st.markdown('<div class="section-heading">Analysis results</div>', unsafe_allow_html=True)
    summary = results.get("summary", {})
    if results.get("video_note"):
        st.markdown(
            '<div class="notice notice-warn">' + html.escape(results["video_note"]) + '</div>',
            unsafe_allow_html=True,
        )
    st.markdown(build_score_banner(summary), unsafe_allow_html=True)
    st.markdown(build_angle_tiles(summary), unsafe_allow_html=True)
    video_col, chart_col = st.columns([1.05, 1], gap="large")
    with video_col:
        with st.container(border=True):
            render_video_card(results)
    with chart_col:
        with st.container(border=True):
            render_chart_card(summary, results.get("grades", []))
    render_score_details(summary)


def render_video_card(results):
    st.markdown(
        '<div class="eyebrow">Annotated video</div>'
        '<div class="section-title" style="margin-bottom:.5rem">Your shot with skeleton and score</div>',
        unsafe_allow_html=True,
    )
    path_raw = results.get("annotated_path")
    path = Path(path_raw) if path_raw else None
    if path is None or not path.is_file():
        st.markdown(
            '<div class="notice notice-warn">No annotated video is available for this analysis. '
            'The frame scores and angles are still shown.</div>',
            unsafe_allow_html=True,
        )
        return
    try:
        st.video(path.read_bytes(), format="video/mp4")
        st.caption("The backend draws the tracked arm and leg lines and writes the frame form score at the top left.")
        st.download_button(
            "Download annotated video",
            data=path.read_bytes(),
            file_name="5six_annotated_shot.mp4",
            mime="video/mp4",
            use_container_width=True,
            key="download_annotated_video",
        )
    except OSError as exc:
        st.markdown(
            '<div class="notice notice-warn">The annotated video could not be read: '
            + html.escape(str(exc)) + '</div>',
            unsafe_allow_html=True,
        )


def render_chart_card(summary, grades):
    st.markdown(
        '<div class="eyebrow">Form score over time</div>'
        '<div class="section-title" style="margin-bottom:.5rem">Every analyzed frame</div>',
        unsafe_allow_html=True,
    )
    svg = build_score_chart_svg(grades, summary.get("fps"))
    if not svg:
        st.markdown(
            '<div class="notice notice-warn">There are no frame scores to plot for this video.</div>',
            unsafe_allow_html=True,
        )
        return
    st.markdown('<div class="chart-wrap">' + svg + '</div>', unsafe_allow_html=True)
    st.caption(
        "Each line joins frames with a score. A gap is a frame with too few visible joints to score. "
        "The dashed line is the average."
    )


def render_score_details(summary):
    duration_text = format_duration(summary.get("duration"))
    fps_text = f"{safe_positive_float(summary.get('fps'), 30.0):.1f}"
    seconds = summary.get("analysis_seconds", 0)
    with st.expander("How the form score is calculated"):
        st.markdown(
            "- **Overall score:** 0.45 &times; elbow score + 0.55 &times; knee score. "
            "If only one part is available, the score uses that one. If neither is available, the frame gets no score.\n"
            f"- **Elbow score:** the elbow of the shooting hand. 100 points between {ELBOW_TARGET_LOW} and {ELBOW_TARGET_HIGH} degrees. "
            f"Below {ELBOW_TARGET_LOW} degrees it drops by 1.5 points per degree. Above {ELBOW_TARGET_HIGH} degrees it drops by 2 points per degree.\n"
            f"- **Knee score:** the average of the left and right knee angles. 100 points between {KNEE_TARGET_LOW} and {KNEE_TARGET_HIGH} degrees. "
            f"Below {KNEE_TARGET_LOW} degrees it drops by 1.5 points per degree. Above {KNEE_TARGET_HIGH} degrees it drops by 2 points per degree.\n"
            "- **Limits:** scores stop at 0. A joint counts only when its visibility is at least 0.5, so frames with hidden joints can miss one or both parts.\n"
            f"- **This clip:** {duration_text} of video at {fps_text} frames per second. Analysis took {seconds} seconds.\n"
        )


# ---------------------------------------------------------------------------
# Shared layout
# ---------------------------------------------------------------------------


def render_hero():
    st.markdown(
        '<div class="hero">'
        '<div class="brand-row"><div class="brand-mark">5<span>SIX</span></div>'
        '<div><div class="brand-name">SHOT TRACKER</div>'
        '<div class="brand-tag">AI-assisted jump-shot form analysis</div></div></div>'
        '<div class="hero-pills"><span class="pill">Pose tracking</span>'
        '<span class="pill">Frame-by-frame form score</span>'
        '<span class="pill">Annotated video</span></div></div>',
        unsafe_allow_html=True,
    )


def render_sidebar():
    with st.sidebar:
        if LOGO_PATH.is_file():
            st.image(str(LOGO_PATH), width=170)
        else:
            st.markdown(
                '<div class="side-brand">5<span>SIX</span><em>SHOT TRACKER</em></div>'
                '<div class="side-caption">Jump-shot form analysis</div>',
                unsafe_allow_html=True,
            )
        st.radio(
            "Navigation",
            [NAV_ANALYZE, NAV_HOW, NAV_PRIVACY],
            key="nav",
            label_visibility="collapsed",
        )
        st.markdown('<div class="side-divider"></div>', unsafe_allow_html=True)
        render_delete_panel(source="sidebar")
        st.markdown('<div class="side-divider"></div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="side-card-text">This tool is a training aid. It is not medical or '
            'professional coaching advice. See <strong>Privacy &amp; data</strong> for how videos '
            'are handled.</div>',
            unsafe_allow_html=True,
        )


def render_footer():
    st.markdown(
        '<div class="app-footer"><span>5SIX Shot Tracker &middot; Jump-shot form analysis</span>'
        '<span>Training aid only. Not medical or professional coaching advice.</span></div>',
        unsafe_allow_html=True,
    )


def render_backend_error(exc):
    st.error("The backend modules could not be loaded: " + str(exc))
    st.markdown(
        '<div class="notice notice-warn">This frontend uses <code>inspectvideo.py</code>, '
        '<code>pose_tracker.py</code> and <code>grading_module.py</code> from the same folder. '
        'Install the requirements with <code>pip install -r requirements.txt</code> and make sure '
        'these files, plus <code>angles.py</code>, <code>skeleton.py</code> and '
        '<code>' + MODEL_FILENAME + '</code>, are next to <code>frontend.py</code>.</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Privacy and data page
# ---------------------------------------------------------------------------


def _policy_card(title, body, tag=None, tag_class="muted"):
    tag_html = f'<span class="policy-tag {tag_class}">{tag}</span>' if tag else ""
    return f'<div class="policy-card"><h3>{title}{tag_html}</h3>{body}</div>'


def render_privacy_page():
    st.markdown(
        '<div class="section-heading" style="margin-top:.2rem">Privacy and your data</div>'
        '<div class="muted-text" style="margin-bottom:1rem">What 5SIX Shot Tracker does with your '
        'video, what it stores, and how to delete it. Tags show what was checked in the supplied '
        'project files and what could not be checked.</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="eyebrow">Your control</div>'
        '<div class="section-title">Delete your session data</div>',
        unsafe_allow_html=True,
    )
    render_delete_panel(source="privacy")
    st.markdown('<div class="section-heading" style="font-size:1.15rem">Privacy policy</div>', unsafe_allow_html=True)

    verified = ("Verified in supplied files", "verified")
    unverified = ("Not verifiable from supplied files", "unverified")
    cards = [
        _policy_card(
            "What information you provide",
            "<p>To use the analyzer you provide a video file of a basketball shot and your shooting "
            "hand (right or left). This frontend does not ask for an account, name, email address, "
            "or phone number. A video can still identify you or other people. Treat it as personal data.</p>",
            *verified,
        ),
        _policy_card(
            "Why your video is processed",
            "<p>Your video is processed for one purpose: to measure body angles in each frame and show "
            "you a form score and an annotated video. The supplied code does not use your video for any "
            "other purpose.</p>",
            *verified,
        ),
        _policy_card(
            "How the video is processed",
            "<p>Analysis runs on the server that hosts the app. OpenCV reads the video frame by frame. "
            "A MediaPipe pose model (<code>pose_landmarker_lite.task</code>) finds body landmarks. "
            "The backend calculates elbow and knee angles, draws a skeleton, and writes a form score "
            "on an annotated copy of the video. The supplied backend code does not call an external AI "
            "service or cloud API.</p>",
            *verified,
        ),
        _policy_card(
            "How files are handled and stored",
            "<ul><li>This frontend creates a separate temporary folder for each browser session "
            "(for example <code>/tmp/5six_session_...</code>).</li>"
            "<li>Your upload is saved there as <code>source.&lt;ext&gt;</code>. The original file name "
            "is kept for display only.</li>"
            "<li>The backend writes <code>annotated_video.mp4</code> in the app's working folder. "
            "The frontend moves it into the session folder straight after the analysis.</li>"
            "<li>Frame scores, averages and video settings are held in the server-side session state "
            "while your browser session is open.</li>"
            "<li>When you start a new analysis in the same session, the files from the previous "
            "analysis are removed first.</li></ul>",
            *verified,
        ),
        _policy_card(
            "Retention: how long files stay",
            "<p>Session files stay on the server until one of these events:</p>"
            "<ul><li>you click <strong>Delete my data</strong>;</li>"
            "<li>you start a new analysis in the same session;</li>"
            "<li>your browser session ends (results in session state are released, but the temporary "
            "files might stay);</li>"
            "<li>the operating system or hosting provider clears its temporary folder, or the server "
            "restarts or redeploys.</li></ul>"
            "<p>This frontend does not remove the session folder automatically when the browser tab "
            "closes, because Streamlit does not give the app a reliable session-ended event. We cannot "
            "confirm the temporary-folder cleanup schedule of your hosting environment from the "
            "supplied files.</p>",
            *unverified,
        ),
        _policy_card(
            "Third-party hosting and infrastructure",
            "<p>The supplied files contain only the application code. They do not show where the app "
            "is hosted, so we cannot verify the hosting provider, server location, access logs, "
            "backups, snapshots or container behaviour. The hosting provider may record standard "
            "access data such as IP address, time and requested path, and may keep backups for a "
            "period set by its own policy. Check the hosting provider's privacy policy before you "
            "upload videos of other people.</p>"
            "<p>The app uses these libraries: Streamlit (web interface), OpenCV, MediaPipe and NumPy. "
            "No analytics, advertising or crash-reporting service is present in the supplied code.</p>",
            *unverified,
        ),
        _policy_card(
            "Cookies and browser storage",
            "<p>The supplied files contain no code that sets cookies or reads browser storage. "
            "Streamlit keeps your session while the page is open, usually over a WebSocket "
            "connection, and Streamlit or the hosting provider may use cookies or browser storage "
            "for session handling and security. The exact cookies and storage keys depend on the "
            "Streamlit version and the hosting configuration, which the supplied files do not show.</p>",
            *unverified,
        ),
        _policy_card(
            "Streamlit usage statistics",
            "<p>Streamlit has an optional setting that sends usage statistics to the Streamlit project. "
            "The supplied files do not show whether this setting is enabled on your deployment. If it "
            "is enabled, framework usage data can be sent to Streamlit. We cannot verify what that "
            "data contains from the supplied files.</p>",
            *unverified,
        ),
        _policy_card(
            "Deleting your data",
            "<p>The <strong>Delete my data</strong> control removes the files in this session's "
            "temporary folder (your uploaded video and the annotated video), clears the session "
            "state, and resets the file selection. It reports each file it removed and any file it "
            "could not remove.</p>"
            "<p>Deletion has limits. It does not remove: files that belong to other sessions or other "
            "users; server access logs; backups or snapshots held by the hosting provider; data that "
            "another person already copied or downloaded. The backend writes "
            "<code>annotated_video.mp4</code> to a shared working folder and does not accept an output "
            "path, so the frontend runs one analysis at a time in a server process and moves the file "
            "into the session folder immediately. If the app runs with several worker processes at "
            "the same time, two analyses could collide. A fully safe parallel design needs a backend "
            "change.</p>",
            *verified,
        ),
        _policy_card(
            "What cannot be verified from the supplied files",
            "<ul><li>Hosting provider, server location and jurisdiction.</li>"
            "<li>Access-log content and retention period.</li>"
            "<li>Backup, snapshot and disaster-recovery retention.</li>"
            "<li>Whether the deployment uses several worker processes.</li>"
            "<li>Streamlit version, configuration, cookie names and usage-statistics setting.</li>"
            "<li>Any proxy, CDN or load balancer in front of the app and whether it logs request data.</li>"
            "<li>Whether the operating system clears temporary folders on a schedule.</li></ul>"
            "<p>Do not treat this policy as proof that data is fully erased after deletion. The "
            "frontend can confirm only what this session removed from its own temporary folder.</p>",
            *unverified,
        ),
    ]
    st.markdown("".join(cards), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# How it works page
# ---------------------------------------------------------------------------


def render_how_page():
    st.markdown('<div class="section-heading" style="margin-top:.2rem">How the analysis works</div>', unsafe_allow_html=True)
    steps = [
        ("1", "Upload a clip", "Choose a short video of one jump shot. One player, full body in frame, good lighting."),
        ("2", "Pick the shooting hand", "The elbow on that side is used for the elbow score. Both knees are averaged for the knee score."),
        ("3", "The tracker reads each frame", "OpenCV reads frames, MediaPipe finds body landmarks, and the backend measures elbow and knee angles and draws the tracked limbs."),
        ("4", "You get a score and video", "Each frame is scored. You see an average score, the best and lowest frames, angle checks and the annotated video."),
    ]
    steps_html = "".join(
        f'<div class="step"><div class="step-num">{num}</div><div class="step-title">{title}</div>'
        f'<div class="step-text">{text}</div></div>'
        for num, title, text in steps
    )
    st.markdown('<div class="steps">' + steps_html + '</div>', unsafe_allow_html=True)
    verified = ("Verified in supplied files", "verified")
    cards = [
        _policy_card(
            "What the tracker measures",
            "<p>For each frame the backend reads 33 body landmarks from the MediaPipe pose model. "
            "It uses the shoulder, elbow and wrist of each arm, and the hip, knee and ankle of each "
            "leg. A joint is used only when the model reports visibility of at least 0.5. Elbow and "
            "knee angles come from these points. The skeleton lines are drawn on the video and the "
            "frame score is written at the top left.</p>",
            *verified,
        ),
        _policy_card(
            "How the form score is calculated",
            "<ul>"
            f"<li><strong>Overall score:</strong> 0.45 x elbow score + 0.55 x knee score. If only one part is available, the score uses that one. If neither is available, the frame gets no score.</li>"
            f"<li><strong>Elbow score:</strong> the shooting-hand elbow. 100 points between {ELBOW_TARGET_LOW} and {ELBOW_TARGET_HIGH} degrees. Below {ELBOW_TARGET_LOW} degrees it drops by 1.5 points per degree. Above {ELBOW_TARGET_HIGH} degrees it drops by 2 points per degree.</li>"
            f"<li><strong>Knee score:</strong> the average of the left and right knee angles. 100 points between {KNEE_TARGET_LOW} and {KNEE_TARGET_HIGH} degrees. Below {KNEE_TARGET_LOW} degrees it drops by 1.5 points per degree. Above {KNEE_TARGET_HIGH} degrees it drops by 2 points per degree.</li>"
            "<li><strong>Floor:</strong> no score goes below 0.</li></ul>",
            *verified,
        ),
        _policy_card(
            "Tips for a clear analysis",
            "<ul><li>Film from the side or from a 45 degree angle so the elbow and knee angles are visible.</li>"
            "<li>Keep the player from head to feet in the frame for the whole shot.</li>"
            "<li>Use a steady camera and good lighting. Avoid a strong backlight.</li>"
            "<li>Use one player per clip and a plain background.</li>"
            "<li>Keep clips short. Analysis runs one pose detection per frame, so long clips take longer.</li></ul>",
        ),
        _policy_card(
            "Limits and things that change the score",
            "<ul><li>The tracker follows one person. Other people in the frame can confuse it.</li>"
            "<li>Loose clothing, occlusion, low light or motion blur can hide joints and cause missing or jumping scores.</li>"
            "<li>Frames where the joints are not visible enough get no score. This is why the number of scored frames can be lower than the total.</li>"
            "<li>The annotated video needs an H.264 (avc1) encoder in OpenCV. If the encoder is missing, the annotated video is not written, but frame scores are still calculated.</li>"
            "<li>The score measures joint angles in the video. Use it as a training aid, not as professional coaching advice.</li></ul>",
        ),
    ]
    st.markdown("".join(cards), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def main():
    st.set_page_config(
        page_title="5SIX Shot Tracker",
        page_icon="🏀",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CSS, unsafe_allow_html=True)
    init_session_state()
    render_sidebar()
    render_hero()
    nav = st.session_state.get("nav", NAV_ANALYZE)
    if nav == NAV_PRIVACY:
        render_privacy_page()
    elif BACKEND_IMPORT_ERROR is not None:
        render_backend_error(BACKEND_IMPORT_ERROR)
    elif nav == NAV_HOW:
        render_how_page()
    else:
        render_analyze_page()
    render_footer()


if __name__ == "__main__":
    main()





