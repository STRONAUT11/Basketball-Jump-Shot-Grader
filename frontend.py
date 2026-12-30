import streamlit as st
import tempfile as tmp
import os
from pose_tracker import track_pose
st.set_page_config(page_title="Shot Tracker", page_icon=":basketball:", layout="wide")
st.markdown("""
    <style>
    .stApp {
        background-color: #001A3D;
        }
        h1, p {
    text-align: center;
    }
    .block-container {
    padding-top: 2rem;
    }
    </style>
    """, unsafe_allow_html=True)
left, middle, right = st.columns([1, 2, 1])

with middle:
    st.title("5SIX Shot Tracker")
    st.write("A basketball shot tracker that uses pose estimation to analyze your shooting form and provide feedback. Made by 5SIX.")
with middle:
    uploaded_video = st.file_uploader("Upload a video file", type=["mp4", "mov", "avi"], key="video_file")
if uploaded_video is not None:
    left, middle, right = st.columns([1, 2, 1])

    with middle:
        st.video(uploaded_video, width=356)
        shooting_hand = st.selectbox(
        "Select your shooting hand",
        ["right", "left"]
        )
        if st.button("Analyze Video"):
            temp_vid = tmp.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_video.name)[1])
            temp_vid.write(uploaded_video.getvalue())
            temp_vid.close()
            video_path = temp_vid.name
            try:
                frames_out, output_path = track_pose(video_path, shooting_hand,)
                elbow_key = f"{shooting_hand}_elbow_angle"

                elbow_angles = [
                    frame[elbow_key]
                    for frame in frames_out
                    if frame.get(elbow_key) is not None
                ]
                knee_angles = []

                for frame in frames_out:
                    available_knees = [
                        frame.get("right_knee_angle"),
                        frame.get("left_knee_angle")
                    ]

                    available_knees = [
                        angle for angle in available_knees if angle is not None
                    ]

                    if available_knees:
                        knee_angles.append(sum(available_knees) / len(available_knees))
                if elbow_angles:
                    st.write("Elbow angle range:", round(min(elbow_angles)), round(max(elbow_angles)))
                    st.write("Average elbow angle:", round(sum(elbow_angles) / len(elbow_angles)))

                if knee_angles:
                    st.write("Knee angle range:", round(min(knee_angles)), round(max(knee_angles)))
                    st.write("Average knee angle:", round(sum(knee_angles) / len(knee_angles)))
                valid_grades = [
                    frame["grade"]
                    for frame in frames_out
                    if frame.get("grade") is not None
                ]
                if valid_grades:
                    average_grade = sum(valid_grades) / len(valid_grades)
                    st.metric("Average Form Score", f"{average_grade:.0f}/100")
                st.success("Video analysis complete!")
                st.video(output_path)
                st.write("Frames processed:", len(frames_out))
            except RuntimeError as u:
                st.error(str(u))

            finally:
                os.remove(video_path)