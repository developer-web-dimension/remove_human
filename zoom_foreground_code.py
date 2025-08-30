import cv2
import mediapipe as mp
import numpy as np
from collections import deque
from scipy.ndimage import label

mp_selfie_segmentation = mp.solutions.selfie_segmentation

def create_smooth_mask(mask, iterations=3, blur_kernel=(31, 31)):
    kernel = np.ones((5, 5), np.uint8)
    dilated_mask = cv2.dilate(mask, kernel, iterations=iterations)
    eroded_mask = cv2.erode(dilated_mask, kernel, iterations=iterations // 2)

    smooth_mask = cv2.GaussianBlur(eroded_mask.astype(float), blur_kernel, 0)
    if smooth_mask.max() > 0:
        smooth_mask = smooth_mask / smooth_mask.max()
    else:
        smooth_mask = np.zeros_like(smooth_mask)

    return smooth_mask

def filter_largest_object(binary_mask):
    labeled_mask, num_features = label(binary_mask)
    if num_features < 1:
        return binary_mask

    largest_component = max(range(1, num_features + 1), key=lambda c: np.sum(labeled_mask == c))
    filtered_mask = (labeled_mask == largest_component).astype(np.uint8)

    return filtered_mask

def apply_zoom(image, scale):
    height, width, _ = image.shape
    centerX, centerY = height // 2, width // 2
    radiusX, radiusY = int(scale * height / 100), int(scale * width / 100)
    minX, maxX = max(centerX - radiusX, 0), min(centerX + radiusX, height)
    minY, maxY = max(centerY - radiusY, 0), min(centerY + radiusY, width)
    cropped = image[minX:maxX, minY:maxY]
    return cv2.resize(cropped, (width, height))

foreground_cap = cv2.VideoCapture(0)
background_cap = cv2.VideoCapture(2)

if not foreground_cap.isOpened():
    print("Error: Foreground camera could not be opened.")
    exit()

if not background_cap.isOpened():
    print("Error: Background camera could not be opened.")
    exit()

scalefg = 40
scalebg = 60
with mp_selfie_segmentation.SelfieSegmentation(model_selection=1) as selfie_segmentation:
    while foreground_cap.isOpened() and background_cap.isOpened():
        ret_fg, frame_fg = foreground_cap.read()
        ret_bg, frame_bg = background_cap.read()

        if not (ret_fg and ret_bg):
            break

        frame_fg = apply_zoom(frame_fg, scalefg)
        frame_bg = apply_zoom(frame_bg, scalebg)

        frame_fg_rgb = cv2.cvtColor(frame_fg, cv2.COLOR_BGR2RGB)
        results = selfie_segmentation.process(frame_fg_rgb)

        if results.segmentation_mask is not None:
            mask = (results.segmentation_mask > 0.7).astype(np.uint8)
            mask = filter_largest_object(mask)
            smooth_mask = create_smooth_mask(mask)
            mask_3d = np.stack((smooth_mask,) * 3, axis=-1)
            inpainted_foreground = frame_fg * (1 - mask_3d) + frame_bg * mask_3d
            output = cv2.resize(inpainted_foreground.astype(np.uint8), (640, 480))
            frame_fg = cv2.resize(frame_fg, (640, 480))
            frame_bg = cv2.resize(frame_bg, (640, 480))

            cv2.imshow('Foreground', frame_fg)
            cv2.imshow('Background', frame_bg)
            cv2.imshow('Inpainted Output', output)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('+') and scale < 50:
            scale += 2
        elif key == ord('-') and scale > 10:
            scale -= 2

foreground_cap.release()
background_cap.release()
cv2.destroyAllWindows()
