"""Sanity check: ML packages import and torch is a CPU build."""

import cv2
import matplotlib
import numpy
import serial
import sklearn
import torch
import torchvision

print("numpy", numpy.__version__)
print("opencv", cv2.__version__)
print("sklearn", sklearn.__version__)
print("matplotlib", matplotlib.__version__)
print("pyserial", serial.__version__)
print("torch", torch.__version__, "cuda:", torch.cuda.is_available())
print("torchvision", torchvision.__version__)

build = cv2.getBuildInformation()
for key in ("GTK+", "V4L/V4L2"):
    line = next((ln.strip() for ln in build.splitlines() if ln.strip().startswith(key)), None)
    print("opencv", line or f"{key}: not found")
