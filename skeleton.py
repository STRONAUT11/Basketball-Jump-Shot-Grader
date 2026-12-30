import cv2
def draw_skeleton(frame, arms, legs):
    arm_connections = [(0, 1), (1, 2)]
    leg_connections = [(0, 1), (1, 2)]
    if arms:
        for items in arm_connections:
            start_x = int(arms[items[0]][0])
            start_y = int(arms[items[0]][1])
            end_x = int(arms[items[1]][0])
            end_y = int(arms[items[1]][1])
            start_point = (start_x, start_y)
            end_point = (end_x, end_y)
            cv2.line(frame, start_point, end_point, (255, 255, 0), 20)
    
    if legs:
        for items in leg_connections:
            start_x = int(legs[items[0]][0])
            start_y = int(legs[items[0]][1])
            end_x = int(legs[items[1]][0])
            end_y = int(legs[items[1]][1])
            start_point = (start_x, start_y)
            end_point = (end_x, end_y)
            cv2.line(frame, start_point, end_point, (255, 255, 0), 20)
    return frame
  


