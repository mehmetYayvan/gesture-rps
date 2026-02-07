"""Main entry point for Gesture Rock Paper Scissors."""

import cv2
import time
import sys
import os

# Add src to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.detector import HandDetector, Gesture
from src.game import Game, GameResult


class GameUI:
    """Main game UI with webcam display."""

    # UI Colors (BGR)
    WHITE = (255, 255, 255)
    BLACK = (0, 0, 0)
    GREEN = (0, 255, 0)
    RED = (0, 0, 255)
    YELLOW = (0, 255, 255)
    BLUE = (255, 0, 0)

    # Gesture symbols for display
    GESTURE_DISPLAY = {
        Gesture.ROCK: "ROCK",
        Gesture.PAPER: "PAPER",
        Gesture.SCISSORS: "SCISSORS",
        Gesture.UNKNOWN: "?",
    }

    def __init__(self):
        """Initialize the game UI."""
        self.detector = HandDetector()
        self.game = Game()
        self.cap = None

        # Game state
        self.countdown_active = False
        self.countdown_start = 0
        self.countdown_duration = 3
        self.show_result_until = 0
        self.result_duration = 2

    def run(self) -> None:
        """Run the main game loop."""
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            print("Error: Could not open webcam")
            return

        # Set camera resolution
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        print("Gesture Rock Paper Scissors")
        print("Press SPACE to play, Q to quit")

        while True:
            ret, frame = self.cap.read()
            if not ret:
                break

            # Flip horizontally for mirror effect
            frame = cv2.flip(frame, 1)

            # Detect gesture
            result = self.detector.detect(frame)

            # Draw hand landmarks
            self.detector.draw_landmarks(frame, result.landmarks)

            # Handle game state
            current_time = time.time()

            if self.countdown_active:
                elapsed = current_time - self.countdown_start
                remaining = self.countdown_duration - elapsed

                if remaining > 0:
                    # Show countdown
                    self._draw_countdown(frame, int(remaining) + 1)
                else:
                    # Countdown finished - capture gesture and play
                    self.countdown_active = False
                    game_result = self.game.play_round(result.gesture)
                    self.show_result_until = current_time + self.result_duration

            elif current_time < self.show_result_until:
                # Show round result
                self._draw_result(frame)
            else:
                # Idle - show current detection
                self._draw_idle(frame, result.gesture)

            # Draw score and info
            self._draw_score(frame)
            self._draw_instructions(frame)

            # Show frame
            cv2.imshow("Gesture Rock Paper Scissors", frame)

            # Handle input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord(' ') and not self.countdown_active:
                self.countdown_active = True
                self.countdown_start = time.time()
            elif key == ord('r'):
                self.game.reset()

        self._cleanup()

    def _draw_countdown(self, frame, number: int) -> None:
        """Draw countdown number on frame."""
        h, w = frame.shape[:2]
        text = str(number) if number > 0 else "GO!"
        font_scale = 4.0
        thickness = 8

        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0]
        x = (w - text_size[0]) // 2
        y = (h + text_size[1]) // 2

        # Draw shadow
        cv2.putText(frame, text, (x + 3, y + 3), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, self.BLACK, thickness + 2)
        # Draw text
        cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, self.YELLOW, thickness)

    def _draw_result(self, frame) -> None:
        """Draw round result on frame."""
        h, w = frame.shape[:2]
        state = self.game.state

        # Result color
        if state.last_result == GameResult.WIN:
            color = self.GREEN
            text = "YOU WIN!"
        elif state.last_result == GameResult.LOSE:
            color = self.RED
            text = "YOU LOSE!"
        else:
            color = self.YELLOW
            text = "DRAW!"

        # Draw main result
        font_scale = 2.0
        thickness = 4
        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0]
        x = (w - text_size[0]) // 2
        y = h // 3

        cv2.putText(frame, text, (x + 2, y + 2), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, self.BLACK, thickness + 1)
        cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, color, thickness)

        # Draw gestures comparison
        player_gesture = self.GESTURE_DISPLAY[state.player_gesture]
        ai_gesture = self.GESTURE_DISPLAY[state.ai_gesture]
        comparison = f"You: {player_gesture}  vs  AI: {ai_gesture}"

        font_scale = 1.0
        thickness = 2
        text_size = cv2.getTextSize(comparison, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0]
        x = (w - text_size[0]) // 2
        y = h // 2

        cv2.putText(frame, comparison, (x + 1, y + 1), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, self.BLACK, thickness + 1)
        cv2.putText(frame, comparison, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, self.WHITE, thickness)

    def _draw_idle(self, frame, gesture: Gesture) -> None:
        """Draw idle state with current gesture detection."""
        h, w = frame.shape[:2]

        # Show detected gesture
        gesture_text = f"Detected: {self.GESTURE_DISPLAY[gesture]}"
        font_scale = 1.0
        thickness = 2

        x = 20
        y = h - 60

        color = self.GREEN if gesture != Gesture.UNKNOWN else self.YELLOW
        cv2.putText(frame, gesture_text, (x + 1, y + 1), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, self.BLACK, thickness + 1)
        cv2.putText(frame, gesture_text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, color, thickness)

    def _draw_score(self, frame) -> None:
        """Draw score overlay."""
        h, w = frame.shape[:2]
        state = self.game.state

        # Score
        score_text = f"You {state.player_score} - {state.ai_score} AI"
        font_scale = 1.0
        thickness = 2

        x = 20
        y = 40

        cv2.putText(frame, score_text, (x + 1, y + 1), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, self.BLACK, thickness + 1)
        cv2.putText(frame, score_text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, self.WHITE, thickness)

        # Streak
        if state.streak > 0:
            streak_text = f"Streak: {state.streak}"
            y = 80
            color = self.GREEN if state.streak >= 3 else self.YELLOW

            cv2.putText(frame, streak_text, (x + 1, y + 1), cv2.FONT_HERSHEY_SIMPLEX,
                        font_scale, self.BLACK, thickness + 1)
            cv2.putText(frame, streak_text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                        font_scale, color, thickness)

    def _draw_instructions(self, frame) -> None:
        """Draw instructions overlay."""
        h, w = frame.shape[:2]

        instructions = "SPACE: Play | R: Reset | Q: Quit"
        font_scale = 0.6
        thickness = 1

        text_size = cv2.getTextSize(instructions, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0]
        x = (w - text_size[0]) // 2
        y = h - 20

        cv2.putText(frame, instructions, (x + 1, y + 1), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, self.BLACK, thickness + 1)
        cv2.putText(frame, instructions, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, self.WHITE, thickness)

    def _cleanup(self) -> None:
        """Clean up resources."""
        if self.cap:
            self.cap.release()
        self.detector.release()
        cv2.destroyAllWindows()


def main():
    """Entry point."""
    ui = GameUI()
    ui.run()


if __name__ == "__main__":
    main()
