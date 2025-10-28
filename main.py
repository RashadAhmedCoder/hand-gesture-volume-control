import cv2
import numpy as np
import hand_track_module as htm
import math
import osascript

cam_width, cam_height = 640, 480
cap = cv2.VideoCapture(1)
cap.set(3, cam_width)
cap.set(4, cam_height)

p_length = 0

detector = htm.HandDetector(detection_con=0.7)

while True:
    success, img = cap.read()
    detector.find_hands(img, draw=False)
    landmark_list = detector.find_position(img, draw=False)
    if len(landmark_list) != 0:
        x1, y1 = landmark_list[4][1],landmark_list[4][2]
        x2, y2 = landmark_list[8][1], landmark_list[8][2]
        midpoint_x, midpoint_y = (x1+x2)//2, (y1+y2)//2

        cv2.circle(img, (x1, y1), 13, (0, 0, 0), cv2.FILLED)
        cv2.circle(img, (x2, y2), 13, (0, 0, 0), cv2.FILLED)
        cv2.line(img, (x1, y1), (x2, y2), (0, 0, 0),3)
        cv2.circle(img, (midpoint_x, midpoint_y), 13, (0, 0, 0), cv2.FILLED)

        length = math.hypot(x2 - x1, y2 - y1)

        if length > 40 and length < 320:
            volume = np.interp(length, [40, 320], [0, 100])
            osascript.osascript(f"set volume output volume {volume}")

        if length < p_length:
            cv2.line(img, (x1, y1), (x2, y2), (0, 0, 153), 3)
            cv2.circle(img, (x1, y1), 13, (0, 0, 153), cv2.FILLED)
            cv2.circle(img, (x2, y2), 13, (0, 0, 153), cv2.FILLED)
            cv2.circle(img, (midpoint_x, midpoint_y), 13, (0, 0, 153), cv2.FILLED)
            cv2.putText(img, 'Volume is decreasing', (20, 50), cv2.FONT_HERSHEY_DUPLEX,
                        1, (0, 0, 153), 3)
        elif length > p_length:
            cv2.line(img, (x1, y1), (x2, y2), (0, 255, 0), 3)
            cv2.circle(img, (x1, y1), 13, (0, 255, 0), cv2.FILLED)
            cv2.circle(img, (x2, y2), 13, (0, 255, 0), cv2.FILLED)
            cv2.circle(img, (midpoint_x, midpoint_y), 13, (0, 255, 0), cv2.FILLED)
            cv2.putText(img, 'Volume is increasing', (20, 50), cv2.FONT_HERSHEY_DUPLEX,
                        1, (0, 255, 0), 3)
        p_length = length

    cv2.imshow("Img", img)
    cv2.waitKey(1)