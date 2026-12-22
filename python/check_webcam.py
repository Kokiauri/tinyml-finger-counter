"""Sanity check: grab one frame from the first webcam (/dev/video0)."""

import sys

import cv2

cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
if not cap.isOpened():
    sys.exit("could not open /dev/video0 (no camera, or user not in the `video` group)")

ok, frame = cap.read()
cap.release()
if not ok:
    sys.exit("camera opened but no frame was returned")

print("frame shape:", frame.shape)
