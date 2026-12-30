KNEE_TARGET_LOW = 100
KNEE_TARGET_HIGH = 155

ELBOW_TARGET_LOW = 50
ELBOW_TARGET_HIGH = 180
def grade_frame(frame, shooting_hand):
    right_elbow_angle = frame.get("right_elbow_angle")
    left_elbow_angle = frame.get("left_elbow_angle")

    right_knee_angle = frame.get("right_knee_angle")
    left_knee_angle = frame.get("left_knee_angle")

    if shooting_hand == "right":
        elbow_angle = right_elbow_angle
    elif shooting_hand == "left":
        elbow_angle = left_elbow_angle
    if right_knee_angle is not None and left_knee_angle is not None:
        knee_angle = (right_knee_angle + left_knee_angle) / 2
    elif right_knee_angle is not None and left_knee_angle is None:
        knee_angle = right_knee_angle   
    elif right_knee_angle is None and left_knee_angle is not None:
        knee_angle = left_knee_angle
    else:
        knee_angle = None
    if knee_angle is None:
        knee_score = None
    elif knee_angle >= KNEE_TARGET_LOW and knee_angle <= KNEE_TARGET_HIGH:
        knee_score = 100
    elif knee_angle > KNEE_TARGET_HIGH:
        knee_score = 100 - 2 * (knee_angle - KNEE_TARGET_HIGH)
    elif knee_angle < KNEE_TARGET_LOW:
        knee_score = 100 - 1.5 * (KNEE_TARGET_LOW - knee_angle)
    if knee_score is not None:
        knee_score = max(0, knee_score)
    if elbow_angle is None:
        elbow_score = None
    elif elbow_angle >= ELBOW_TARGET_LOW and elbow_angle <= ELBOW_TARGET_HIGH:
        elbow_score = 100
    elif elbow_angle > ELBOW_TARGET_HIGH:
        elbow_score = 100 - 2 * (elbow_angle - ELBOW_TARGET_HIGH)
    elif elbow_angle < ELBOW_TARGET_LOW:
        elbow_score = 100 - 1.5 * (ELBOW_TARGET_LOW - elbow_angle)
    if elbow_score is not None:
        elbow_score = max(0, elbow_score)
    if elbow_score is None and knee_score is None:
        ovr_grade = None
    elif elbow_score is not None and knee_score is not None:
        ovr_grade = 0.45 *(elbow_score) + 0.55 *(knee_score)
    elif elbow_score is not None and knee_score is None:
        ovr_grade = elbow_score
    elif elbow_score is None and knee_score is not None:
        ovr_grade = knee_score
    return ovr_grade
