import time
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from joblib import load
from fps import FPS
from thread_utils import FileVideoStream
import warnings
warnings.filterwarnings(action="ignore")

# Load the newly trained Random Forest model
rf = load('model/rf_combined_dataset.joblib')
print(rf)

# Initialize MediaPipe solutions for drawing and pose estimation
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
mp_pose = mp.solutions.pose

# Initialize background subtractor for detecting motion
bg_subtractor = cv2.createBackgroundSubtractorKNN(detectShadows=True)
bg_subtractor.setHistory(50)
bg_subtractor.setDist2Threshold(1500)

# Kernels for morphological operations
erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 5))

# File path to the video
file_path = 'processed_dataset/fall/fall-10.avi'
fvs = FileVideoStream(file_path).start()
time.sleep(1.0)
fps = FPS().start()

# Initialize variables to store frame data and features
frame_index = 0
first_stage_set = np.zeros(fvs.length)
contour_w_set = np.zeros(fvs.length)
contour_h_set = np.zeros(fvs.length)
ratio_set = np.zeros(fvs.length)
angle_set = np.zeros(fvs.length)
centroid_h_set = np.zeros(fvs.length)
down_velocity_set = np.zeros(fvs.length)
foot_x_set = np.zeros(fvs.length)
foot_y_set = np.zeros(fvs.length)

flag = False

# Initialize MediaPipe Pose solution
with mp_pose.Pose(
        model_complexity=1,
        min_detection_confidence=0.75,
        min_tracking_confidence=0.50) as pose:
    while fvs.more():
        if frame_index == 0:
            start_time = time.time()

        # Read and preprocess frame
        image = fvs.read()
        pe_frame = cv2.resize(image, (640, 480))
        pe_frame.flags.writeable = False
        pe_frame = cv2.cvtColor(pe_frame, cv2.COLOR_BGR2RGB)
        results = pose.process(pe_frame)
        pe_frame.flags.writeable = True
        pe_frame = cv2.cvtColor(pe_frame, cv2.COLOR_RGB2BGR)

        # Draw pose landmarks on the frame
        mp_drawing.draw_landmarks(
            image,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS,
            landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style())

        if results.pose_landmarks:
            lm = results.pose_landmarks
            x_set = np.zeros(33)
            y_set = np.zeros(33)

            # Extract landmark coordinates
            for i in range(33):
                x_set[i] = lm.landmark[i].x
                y_set[i] = lm.landmark[i].y

            contour_width = int((np.max(x_set[x_set != 0]) - np.min(x_set[x_set != 0])) * 640)
            contour_height = int((np.max(y_set[y_set != 0]) - np.min(y_set[y_set != 0])) * 480)

            # Draw bounding rectangle for the first 340 frames
            if frame_index < 340:
                cv2.rectangle(pe_frame,
                              (int((np.min(x_set[x_set != 0]) * 640)), int(np.min(y_set[y_set != 0]) * 480)),
                              (int((np.max(x_set[x_set != 0]) * 640)), int(np.max(y_set[y_set != 0]) * 480)),
                              (0, 255, 0),
                              2)
            else:
                cv2.rectangle(pe_frame,
                              (int((np.min(x_set[x_set != 0]) * 640)), int(np.min(y_set[y_set != 0]) * 480)),
                              (int((np.max(x_set[x_set != 0]) * 640)), int(np.max(y_set[y_set != 0]) * 480)),
                              (0, 0, 255),
                              2)
                cv2.putText(pe_frame, 'FALL', (500, 75), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

            
            # Store calculated features
            contour_w_set[frame_index] = round(contour_width, 3)
            contour_h_set[frame_index] = round(contour_height, 3)
            ratio_set[frame_index] = round(contour_width / contour_height, 3)
            centroid_h_set[frame_index] = round((y_set[29] + y_set[30] - y_set[23] - y_set[24]) * 0.5 * 480, 3)
            foot_x_set[frame_index] = round(x_set[31] + x_set[32], 3) * 0.5 * 640
            foot_y_set[frame_index] = round(y_set[31] + y_set[32], 3) * 0.5 * 480

            # Calculate vertical velocity
            if frame_index >= 6:
                if contour_h_set[frame_index] == 0 or contour_h_set[frame_index - 6] == 0:
                    down_velocity_set[frame_index] = 0
                else:
                    down_velocity_set[frame_index] = round(
                        (contour_h_set[frame_index - 6] - contour_h_set[frame_index]) * 0.5 / 0.2, 3)

            # Calculate the angle of the shoulders
            shoulder_x, shoulder_y = np.abs(lm.landmark[11].x - lm.landmark[12].x), np.abs(
                lm.landmark[11].y - lm.landmark[12].y)
            angle_set[frame_index] = round(np.abs((np.arctan(shoulder_y / shoulder_x) / np.pi * 180)), 1)

            # First stage classification: Stand or Fall
            if ratio_set[frame_index] < 0.70 and down_velocity_set[frame_index] < 70:
                cv2.putText(pe_frame, 'STAND', (500, 75), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 3)
                first_stage_set[frame_index] = 3
            else:
                first_stage_set[frame_index] = 10
                # Extract features for second stage classification
                X = np.array([[centroid_h_set[frame_index], contour_w_set[frame_index], ratio_set[frame_index],
                               angle_set[frame_index], down_velocity_set[frame_index]]])
                X_df = pd.DataFrame(X, columns=['centroid_h', 'contour_w', 'ratio', 'angle', 'down_velocity'])
                y = rf.predict(X_df)[0]
                
                # Second stage classification: Temporary Pose, Lying, or Fall
                if y == 0:
                    cv2.putText(pe_frame, 'TEMP POSE', (500, 75), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 3)
                elif y == 1:
                    cv2.putText(pe_frame, 'LYING', (500, 75), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
                elif y == 2:
                    cv2.rectangle(pe_frame,
                                (int((np.min(x_set[x_set != 0]) * 640)), int(np.min(y_set[y_set != 0]) * 480)),
                                (int((np.max(x_set[x_set != 0]) * 640)), int(np.max(y_set[y_set != 0]) * 480)),
                                (0, 0, 255),  # Red color
                                2)
                    cv2.putText(pe_frame, 'FALL', (100, 75), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

        # Display frame index on the frame
        cv2.putText(pe_frame, str(frame_index), (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 3)
        cv2.imshow("Fall Detection", pe_frame)

        # Increment frame index
        frame_index = frame_index + 1

        if cv2.waitKey(1) == 27:
            break

        fps.update()

fps.stop()

print("[INFO] elasped time: {:.2f}".format(fps.elapsed()))
print("[INFO] approx. FPS: {:.2f}".format(fps.fps()))
print("[INFO] approx. num of frames:" + str(fps._numFrames))

end_time = time.time()
elapsed_time = end_time - start_time
print(elapsed_time)

cv2.destroyAllWindows()

