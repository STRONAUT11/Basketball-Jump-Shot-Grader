import cv2


def inspect_video(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Could not open the selected file")

    ok, frame = cap.read()
    if not ok:
        cap.release()
        print("error detected")
        raise RuntimeError("Error occred while performing this operation")

    print(frame.shape)

    clip_info = {
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "frames": cap.get(cv2.CAP_PROP_FRAME_COUNT),
    }
    cap.release()

    seconds = clip_info["frames"] / clip_info["fps"]
    print(seconds)
    print(clip_info)
    return clip_info