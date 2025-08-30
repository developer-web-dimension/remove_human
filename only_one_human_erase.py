import cv2
import mediapipe as mp
import numpy as np
from collections import deque
from scipy.ndimage import label

mp_selfie_segmentation = mp.solutions.selfie_segmentation

class BackgroundReconstructor:
    def __init__(self, buffer_size=60):
        self.background_buffer = deque(maxlen=buffer_size)
        self.stable_background = None

    def update_background(self, frame, mask):
        # Avoid adding frames with too much foreground (user presence)
        mask_foreground_ratio = np.sum(mask) / (mask.shape[0] * mask.shape[1])
        if mask_foreground_ratio > 0.1:  # Ignore frames with significant user presence
            return self.stable_background

        # Identify and store background areas
        background_area = frame * (1 - mask)

        if np.any(background_area):
            self.background_buffer.append(background_area)

        # Compute stable background when buffer is sufficiently filled
        valid_frames = [frame for frame in self.background_buffer if np.any(frame)]
        if valid_frames:
            self.stable_background = np.median(valid_frames, axis=0).astype(np.uint8)
        else:
            self.stable_background = None

        return self.stable_background


def create_smooth_mask(mask, iterations=3, blur_kernel=(31, 31)):
    # Morphological operations to refine mask
    kernel = np.ones((5, 5), np.uint8)
    dilated_mask = cv2.dilate(mask, kernel, iterations=iterations)
    eroded_mask = cv2.erode(dilated_mask, kernel, iterations=iterations // 2)

    # Create smooth transition
    smooth_mask = cv2.GaussianBlur(eroded_mask.astype(float), blur_kernel, 0)
    if smooth_mask.max() > 0:
        smooth_mask = smooth_mask / smooth_mask.max()
    else:
        smooth_mask = np.zeros_like(smooth_mask)

    return smooth_mask


def filter_largest_object(binary_mask):
    """Keeps only the largest connected component in the binary mask."""
    labeled_mask, num_features = label(binary_mask)
    if num_features < 1:
        return binary_mask  # Return original mask if no features are detected

    # Find the largest connected component
    largest_component = max(range(1, num_features + 1), key=lambda c: np.sum(labeled_mask == c))
    filtered_mask = (labeled_mask == largest_component).astype(np.uint8)

    return filtered_mask


# Initialize video capture
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FPS, 10)

# Initialize background reconstructor
bg_reconstructor = BackgroundReconstructor()

# Create a default background (solid color)
default_background = np.ones((480, 640, 3), dtype=np.uint8) * 127  

with mp_selfie_segmentation.SelfieSegmentation(model_selection=1) as selfie_segmentation:
    previous_output = None

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Resize frame for consistent and faster processing
        frame = cv2.resize(frame, (320, 240))  # Lower resolution for speed

        # Resize default background to match frame size
        small_background = cv2.resize(default_background, (320, 240))

        # Convert to RGB for Mediapipe
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Perform segmentation
        results = selfie_segmentation.process(frame_rgb)

        if results.segmentation_mask is not None:
            # Create binary mask with a threshold
            mask = (results.segmentation_mask > 0.7).astype(np.uint8)

            # Keep only the largest connected component
            mask = filter_largest_object(mask)

            # Create smooth mask with soft edges
            smooth_mask = create_smooth_mask(mask)
            mask_3d = np.stack((smooth_mask,) * 3, axis=-1)

            # Update and retrieve background
            current_background = bg_reconstructor.update_background(frame, mask_3d)

            if current_background is None:
                # If background is not stable yet, use the default background
                current_background = small_background

            # Advanced background blending
            output = mask_3d * current_background + (1 - mask_3d) * frame

            # Temporal smoothing
            if previous_output is not None:
                output = cv2.addWeighted(output, 0.7, previous_output, 0.3, 0)

            previous_output = output.copy()

            # Resize back to original resolution for display
            output = cv2.resize(output.astype(np.uint8), (640, 480))
            frame = cv2.resize(frame, (640, 480))

            # Display output
            cv2.imshow('Original', frame)
            cv2.imshow('Seamless Background', output)

        # Break loop on 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

# Cleanup
cap.release()
cv2.destroyAllWindows()
