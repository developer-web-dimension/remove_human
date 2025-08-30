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

foreground_cap = cv2.VideoCapture(0)  # Foreground camera (e.g., human)
background_cap = cv2.VideoCapture(2)  # Background camera (e.g., scene)

if not foreground_cap.isOpened():
    print("Error: Foreground camera could not be opened.")
    exit()

if not background_cap.isOpened():

    print("Error: Background camera could not be opened.")
    exit()


with mp_selfie_segmentation.SelfieSegmentation(model_selection=1) as selfie_segmentation:
    while foreground_cap.isOpened() and background_cap.isOpened():
        ret_fg, frame_fg = foreground_cap.read()
        ret_bg, frame_bg = background_cap.read()

        if not (ret_fg and ret_bg):
            break

        # Resize frames for consistent processing
        frame_fg = cv2.resize(frame_fg, (320, 240))
        frame_bg = cv2.resize(frame_bg, (320, 240))

        # Convert foreground frame to RGB for Mediapipe
        frame_fg_rgb = cv2.cvtColor(frame_fg, cv2.COLOR_BGR2RGB)

        # Perform segmentation on the foreground
        results = selfie_segmentation.process(frame_fg_rgb)

        if results.segmentation_mask is not None:
            # Create a binary mask for the human subject
            mask = (results.segmentation_mask > 0.7).astype(np.uint8)
            mask = filter_largest_object(mask)

            # Create a smooth mask with soft edges
            smooth_mask = create_smooth_mask(mask)
            mask_3d = np.stack((smooth_mask,) * 3, axis=-1)

            # Inpaint the human region in the foreground using the background feed
            inpainted_foreground = frame_fg * (1 - mask_3d) + frame_bg * mask_3d

            # Resize for display
            output = cv2.resize(inpainted_foreground.astype(np.uint8), (640, 480))
            frame_fg = cv2.resize(frame_fg, (640, 480))
            frame_bg = cv2.resize(frame_bg, (640, 480))

            # Display the results
            cv2.imshow('Foreground', frame_fg)
            cv2.imshow('Background', frame_bg)
            cv2.imshow('Inpainted Output', output)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

# Release video captures and close windows
foreground_cap.release()
background_cap.release()
cv2.destroyAllWindows()
