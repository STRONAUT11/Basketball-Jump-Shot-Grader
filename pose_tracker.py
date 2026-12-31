import cv2
import mediapipe as mp
from angles import calculate_angle, distance
from inspectvideo import inspect_video
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from skeleton import draw_skeleton
from grading_module import grade_frame
import subprocess
LEG_JOINTS = {
    "right": (24, 26, 28),
    "left": (23, 25, 27),
}

ARM_JOINTS = {
    "right": (12, 14, 16),
    "left": (11, 13, 15),
}
def get_landmark_triplet(landmarks, indices, min_vis=0.5):
    if landmarks is None:
        return None
    triplet = [landmarks[i] for i in indices]
    if any(landmark.visibility < min_vis for landmark in triplet):
        return None
    elif all(landmark.visibility >= min_vis for landmark in triplet):
        return triplet
def track_pose(video_path, shooting_hand, model_path="pose_landmarker_lite.task", on_frame=None):
    data_track = inspect_video(video_path)
    fps = data_track["fps"]

    if fps is None:
        fps = 30.0
    elif fps <= 0:
        fps = 30.0
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Could not open the video")
    frames_out = []
    temp_output_path = "annotated_video_temp.mp4"
    output_path = "annotated_video.mp4"

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(temp_output_path, fourcc, fps, (width, height))

    print("Video writer opened:", out.isOpened())
    print("Video writer backend:", out.getBackendName() if out.isOpened() else "Not opened")
    frame_idx = 0
    base_config = python.BaseOptions(model_asset_path=model_path)
    pose_config = vision.PoseLandmarkerOptions(
        base_options=base_config,
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1
    )
    detector = vision.PoseLandmarker.create_from_options(
        options=pose_config
    )
    while True:
        ok, frame = cap.read()

        if not ok:
            break

        height, width, channels = frame.shape
        
        frame_conv = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image_object = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_conv)
        time_stamp = frame_idx / fps
        time_ms = int(time_stamp * 1000)
      
        frame_idx += 1

        detection_results = detector.detect_for_video(image_object, time_ms)
        if detection_results.pose_landmarks:
            landmark_store = detection_results.pose_landmarks[0]
        else:
            landmark_store = None  
        ulm_right = get_landmark_triplet(landmark_store, ARM_JOINTS["right"])
        ulm_left = get_landmark_triplet(landmark_store, ARM_JOINTS["left"])
        blm_right = get_landmark_triplet(landmark_store, LEG_JOINTS["right"])
        blm_left = get_landmark_triplet(landmark_store, LEG_JOINTS["left"])
        cords_ulmr = []
        cords_ulml = []
        cords_blmr = []
        cords_blml = []

        if ulm_right is not None:
            for item in ulm_right:
                cords_ulmr.append((item.x*width, item.y*height))


        if ulm_left is not None:
            for item in ulm_left:
                cords_ulml.append((item.x*width, item.y*height))


        if blm_right is not None:
            for item in blm_right:
                cords_blmr.append((item.x*width, item.y*height))


        if blm_left is not None:
            for item in blm_left:
                cords_blml.append((item.x*width, item.y*height))
                # Right arm
        frame = draw_skeleton(frame, cords_ulmr, cords_blmr)
        frame = draw_skeleton(frame, cords_ulml, cords_blml)
        shoulder_right = None
        elbow_right = None
        wrist_right = None

        shoulder_left = None
        elbow_left = None
        wrist_left = None

        hip_right = None
        knee_right = None
        ankle_right = None

        hip_left = None
        knee_left = None
        ankle_left = None
        
        if cords_ulmr:
            shoulder_right = cords_ulmr[0]
            elbow_right = cords_ulmr[1]
            wrist_right = cords_ulmr[2]
        
        # Left arm
        if cords_ulml:
            shoulder_left = cords_ulml[0]
            elbow_left = cords_ulml[1]
            wrist_left = cords_ulml[2]
        # Right leg
        if cords_blmr:
            hip_right = cords_blmr[0]
            knee_right = cords_blmr[1]
            ankle_right = cords_blmr[2]

        # Left leg
        if cords_blml:
            hip_left = cords_blml[0]
            knee_left = cords_blml[1]
            ankle_left = cords_blml[2]
       
        thetab_ulmr = None
        thetab_ulml = None
        thetab_blmr = None
        thetab_blml = None
       
        # Right elbow
        if(shoulder_right is not None
            and elbow_right is not None
            and wrist_right is not None):
            a_right_elbow = distance(elbow_right, wrist_right)
            b_right_elbow = distance(shoulder_right, wrist_right)
            c_right_elbow = distance(shoulder_right, elbow_right)
            thetab_ulmr = calculate_angle(a_right_elbow, b_right_elbow, c_right_elbow)

        # Left elbow
        if(shoulder_left is not None
            and elbow_left is not None
            and wrist_left is not None):
            a_left_elbow = distance(elbow_left, wrist_left)
            b_left_elbow = distance(shoulder_left, wrist_left)
            c_left_elbow = distance(shoulder_left, elbow_left)
            thetab_ulml = calculate_angle(a_left_elbow, b_left_elbow, c_left_elbow)
        # Right knee
        if(hip_right is not None and knee_right is not None and ankle_right is not None):
            a_right_knee = distance(knee_right, ankle_right)
            b_right_knee = distance(hip_right, ankle_right)
            c_right_knee = distance(hip_right, knee_right)
            thetab_blmr = calculate_angle(a_right_knee, b_right_knee, c_right_knee)
        # Left knee
        if(hip_left is not None and knee_left is not None and ankle_left is not None):
            a_left_knee = distance(knee_left, ankle_left)
            b_left_knee = distance(hip_left, ankle_left)
            c_left_knee = distance(hip_left, knee_left)
            thetab_blml = calculate_angle(a_left_knee, b_left_knee, c_left_knee)

        current_frame = {
            "right_elbow_angle": thetab_ulmr,
            "left_elbow_angle": thetab_ulml,
            "right_knee_angle": thetab_blmr,
            "left_knee_angle": thetab_blml,
        }
        frames_out.append(current_frame)
        current_grade = grade_frame(current_frame, shooting_hand)
        if current_grade is not None:
            current_frame["grade"] = current_grade
        cv2.rectangle(
            frame,
            (30, 30),
            (420, 160),
            (35, 45, 55),
            -1
        )
        cv2.putText(
            frame,
            "5SIX | SHOOTING ANALYSIS",
            (50, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
            )
        if current_grade is not None:
            cv2.putText(
                frame,
                f"FORM SCORE: {current_grade:.0f}/100",
                (50, 115),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (255, 255, 255),
                2
            )
        if on_frame is not None:
            on_frame(current_frame)
        out.write(frame)
    cap.release()
    out.release()
    detector.close()
    subprocess.run([
    "ffmpeg", 
     "-y", 
     "-i", temp_output_path,
    "-c:v",
    "libx264",
    "-pix_fmt",
    "yuv420p",
    "-movflags",
    "+faststart",
    "-an",
    output_path,
    ], check=True)


    return frames_out, output_path


        
             
            
            