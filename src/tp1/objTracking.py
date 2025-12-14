import os
import numpy as np

from Detector import detect
from KalmanFilter import KalmanFilter
import cv2

kalman = KalmanFilter(
    dt=0.1,
    u_x=1.0,
    u_y=1.0,
    std_acc=1.0,
    x_std_meas=0.5,
    y_std_meas=0.5,
)


def to_point(vector):
    return tuple(map(int, np.asarray(vector).ravel()))


def draw_square(frame, center, color, size=20):
    half = size // 2
    top_left = (center[0] - half, center[1] - half)
    bottom_right = (center[0] + half, center[1] + half)
    cv2.rectangle(frame, top_left, bottom_right, color, 2)


def annotate(frame, prediction, measurement):
    predicted = to_point(prediction[:2])
    measured = to_point(measurement)
    cv2.circle(frame, predicted, 5, (255, 0, 0), -1)
    cv2.circle(frame, measured, 5, (0, 255, 0), -1)
    draw_square(frame, predicted, (255, 0, 0))
    draw_square(frame, measured, (0, 0, 255))
    for label, center, color in (
        ("Predicted", predicted, (255, 0, 0)),
        ("Measured", measured, (0, 255, 0)),
    ):
        cv2.putText(
            frame,
            label,
            (center[0] - 30, center[1] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            color,
            1,
        )


def build_writer(cap, directory="results"):
    os.makedirs(directory, exist_ok=True)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    filepath = os.path.join(directory, "tracking_output.mp4")
    writer = cv2.VideoWriter(
        filepath,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    return writer


def main():
    cap = cv2.VideoCapture("assets/randomball.avi")
    if not cap.isOpened():
        raise RuntimeError("Impossible d'ouvrir la vidéo")

    writer = build_writer(cap)
    trajectory = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        centers = detect(frame)
        if centers:
            prediction = kalman.predict()
            measurement = centers[0]
            kalman.update(measurement)
            annotate(frame, prediction, measurement)
            trajectory.append(to_point(measurement))
        if len(trajectory) > 1:
            pts = np.array(trajectory, dtype=np.int32)
            cv2.polylines(frame, [pts], False, (0, 255, 255), 2)
        writer.write(frame)

    cap.release()
    writer.release()


if __name__ == "__main__":
    main()
