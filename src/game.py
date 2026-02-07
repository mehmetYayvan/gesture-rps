"""Game logic for Rock Paper Scissors."""

import random
from enum import Enum
from dataclasses import dataclass, field
from .detector import Gesture


class GameResult(Enum):
    """Result of a game round."""
    WIN = "win"
    LOSE = "lose"
    DRAW = "draw"


@dataclass
class GameState:
    """Current state of the game."""
    player_score: int = 0
    ai_score: int = 0
    streak: int = 0
    best_streak: int = 0
    rounds_played: int = 0
    player_gesture: Gesture = field(default=Gesture.UNKNOWN)
    ai_gesture: Gesture = field(default=Gesture.UNKNOWN)
    last_result: GameResult | None = None


class Game:
    """Rock Paper Scissors game logic."""

    # Win matrix: key beats values
    WINS = {
        Gesture.ROCK: Gesture.SCISSORS,
        Gesture.PAPER: Gesture.ROCK,
        Gesture.SCISSORS: Gesture.PAPER,
    }

    GESTURE_SYMBOLS = {
        Gesture.ROCK: "rock",
        Gesture.PAPER: "paper",
        Gesture.SCISSORS: "scissors",
        Gesture.UNKNOWN: "?",
    }

    def __init__(self):
        """Initialize the game."""
        self.state = GameState()

    def reset(self) -> None:
        """Reset the game state."""
        self.state = GameState()

    def play_round(self, player_gesture: Gesture) -> GameResult:
        """Play a round against the AI.

        Args:
            player_gesture: The player's gesture.

        Returns:
            Result of the round.
        """
        if player_gesture == Gesture.UNKNOWN:
            return GameResult.DRAW

        # AI makes a random choice
        ai_gesture = random.choice([Gesture.ROCK, Gesture.PAPER, Gesture.SCISSORS])

        self.state.player_gesture = player_gesture
        self.state.ai_gesture = ai_gesture
        self.state.rounds_played += 1

        # Determine result
        result = self._determine_result(player_gesture, ai_gesture)
        self.state.last_result = result

        # Update scores
        if result == GameResult.WIN:
            self.state.player_score += 1
            self.state.streak += 1
            if self.state.streak > self.state.best_streak:
                self.state.best_streak = self.state.streak
        elif result == GameResult.LOSE:
            self.state.ai_score += 1
            self.state.streak = 0

        return result

    def _determine_result(self, player: Gesture, ai: Gesture) -> GameResult:
        """Determine the result of a round.

        Args:
            player: Player's gesture.
            ai: AI's gesture.

        Returns:
            Win, lose, or draw.
        """
        if player == ai:
            return GameResult.DRAW
        elif self.WINS.get(player) == ai:
            return GameResult.WIN
        else:
            return GameResult.LOSE

    def get_result_text(self) -> str:
        """Get human-readable result text.

        Returns:
            Result message.
        """
        if self.state.last_result is None:
            return "Press SPACE to play!"

        player_sym = self.GESTURE_SYMBOLS[self.state.player_gesture]
        ai_sym = self.GESTURE_SYMBOLS[self.state.ai_gesture]

        if self.state.last_result == GameResult.WIN:
            return f"You WIN! {player_sym} beats {ai_sym}"
        elif self.state.last_result == GameResult.LOSE:
            return f"You LOSE! {ai_sym} beats {player_sym}"
        else:
            return f"DRAW! Both chose {player_sym}"

    def get_score_text(self) -> str:
        """Get the current score as text.

        Returns:
            Score string.
        """
        return f"You {self.state.player_score} - {self.state.ai_score} AI"

    def get_streak_text(self) -> str:
        """Get the current streak as text.

        Returns:
            Streak string.
        """
        if self.state.streak > 0:
            return f"Streak: {self.state.streak}"
        return ""
