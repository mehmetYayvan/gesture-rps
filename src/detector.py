"""Hand gesture detection using MediaPipe Tasks API."""

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from enum import Enum
from dataclasses import dataclass
import urllib.request
import os


class Gesture(Enum):
    """Possible hand gestures."""
    ROCK = "rock"
    PAPER = "paper"
    SCISSORS = "scissors"
    UNKNOWN = "unknown"


@dataclass
class DetectionResult:
    """Result of gesture detection."""
    gesture: Gesture
    confidence: float
    landmarks: list | None = None


class HandDetector:
    """Detects hand gestures using MediaPipe Tasks API."""

    # Landmark indices for fingertips and knuckles
    FINGER_TIPS = [4, 8, 12, 16, 20]  # thumb, index, middle, ring, pinky
    FINGER_PIPS = [2, 6, 10, 14, 18]  # pip joints (below tips)

    MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    MODEL_PATH = "hand_landmarker.task"

    def __init__(self, min_detection_confidence: float = 0.5, min_tracking_confidence: float = 0.5):
        """Initialize the hand detector.

        Args:
            min_detection_confidence: Minimum confidence for detection.
            min_tracking_confidence: Minimum confidence for tracking.
        """
        # Download model if not exists
        if not os.path.exists(self.MODEL_PATH):
            print("Downloading hand landmarker model...")
            urllib.request.urlretrieve(self.MODEL_URL, self.MODEL_PATH)
            print("Model downloaded.")

        # Create hand landmarker
        base_options = python.BaseOptions(model_asset_path=self.MODEL_PATH)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=1,
            min_hand_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self.detector = vision.HandLandmarker.create_from_options(options)

    def detect(self, frame) -> DetectionResult:
        """Detect hand gesture in a frame.

        Args:
            frame: BGR image from OpenCV.

        Returns:
            DetectionResult with gesture and confidence.
        """
        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        results = self.detector.detect(mp_image)

        if not results.hand_landmarks:
            return DetectionResult(gesture=Gesture.UNKNOWN, confidence=0.0)

        hand_landmarks = results.hand_landmarks[0]
        landmarks = [(lm.x, lm.y, lm.z) for lm in hand_landmarks]

        gesture = self._classify_gesture(landmarks)
        confidence = self._calculate_confidence(landmarks, gesture)

        return DetectionResult(
            gesture=gesture,
            confidence=confidence,
            landmarks=landmarks,
        )

    def _classify_gesture(self, landmarks: list) -> Gesture:
        """Classify the gesture based on finger positions.

        Args:
            landmarks: List of (x, y, z) tuples for each landmark.

        Returns:
            Detected gesture.
        """
        fingers_extended = self._count_fingers_extended(landmarks)

        if fingers_extended == 0:
            return Gesture.ROCK
        elif fingers_extended == 5:
            return Gesture.PAPER
        elif fingers_extended == 2:
            # Check if specifically index and middle are extended
            if self._is_scissors(landmarks):
                return Gesture.SCISSORS
            return Gesture.UNKNOWN
        else:
            return Gesture.UNKNOWN

    def _count_fingers_extended(self, landmarks: list) -> int:
        """Count how many fingers are extended.

        Args:
            landmarks: List of (x, y, z) tuples.

        Returns:
            Number of extended fingers (0-5).
        """
        count = 0

        # Thumb: check x-axis (horizontal extension)
        thumb_tip = landmarks[4]
        thumb_ip = landmarks[3]
        thumb_mcp = landmarks[2]

        # Use the wrist and thumb base to determine hand orientation
        wrist = landmarks[0]
        if thumb_mcp[0] > wrist[0]:  # Right hand orientation
            if thumb_tip[0] > thumb_ip[0]:
                count += 1
        else:  # Left hand orientation
            if thumb_tip[0] < thumb_ip[0]:
                count += 1

        # Other fingers: check y-axis (tip above pip means extended)
        for tip_idx, pip_idx in zip(self.FINGER_TIPS[1:], self.FINGER_PIPS[1:]):
            tip = landmarks[tip_idx]
            pip = landmarks[pip_idx]
            if tip[1] < pip[1]:  # tip is above pip (smaller y = higher in image)
                count += 1

        return count

    def _is_scissors(self, landmarks: list) -> bool:
        """Check if the gesture is specifically scissors (index + middle extended).

        Args:
            landmarks: List of (x, y, z) tuples.

        Returns:
            True if index and middle fingers are extended, others closed.
        """
        index_extended = landmarks[8][1] < landmarks[6][1]
        middle_extended = landmarks[12][1] < landmarks[10][1]
        ring_extended = landmarks[16][1] < landmarks[14][1]
        pinky_extended = landmarks[20][1] < landmarks[18][1]

        return index_extended and middle_extended and not ring_extended and not pinky_extended

    def _calculate_confidence(self, landmarks: list, gesture: Gesture) -> float:
        """Calculate confidence score for the detected gesture.

        Args:
            landmarks: List of (x, y, z) tuples.
            gesture: Detected gesture.

        Returns:
            Confidence score between 0 and 1.
        """
        if gesture == Gesture.UNKNOWN:
            return 0.0

        fingers = self._count_fingers_extended(landmarks)

        if gesture == Gesture.ROCK and fingers == 0:
            return 0.9
        elif gesture == Gesture.PAPER and fingers == 5:
            return 0.9
        elif gesture == Gesture.SCISSORS and fingers == 2:
            return 0.85

        return 0.5

    def draw_landmarks(self, frame, landmarks: list | None) -> None:
        """Draw hand landmarks on the frame.

        Args:
            frame: BGR image to draw on.
            landmarks: List of (x, y, z) tuples, or None.
        """
        if landmarks is None:
            return

        h, w, _ = frame.shape
        for i, (x, y, z) in enumerate(landmarks):
            cx, cy = int(x * w), int(y * h)
            color = (0, 255, 0) if i in self.FINGER_TIPS else (255, 0, 0)
            cv2.circle(frame, (cx, cy), 5, color, -1)

        # Draw connections
        connections = [
            (0, 1), (1, 2), (2, 3), (3, 4),  # Thumb
            (0, 5), (5, 6), (6, 7), (7, 8),  # Index
            (0, 9), (9, 10), (10, 11), (11, 12),  # Middle
            (0, 13), (13, 14), (14, 15), (15, 16),  # Ring
            (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky
            (5, 9), (9, 13), (13, 17),  # Palm
        ]

        for start, end in connections:
            x1, y1 = int(landmarks[start][0] * w), int(landmarks[start][1] * h)
            x2, y2 = int(landmarks[end][0] * w), int(landmarks[end][1] * h)
            cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)

    def release(self) -> None:
        """Release resources."""
        pass  # No explicit cleanup needed for Tasks API
