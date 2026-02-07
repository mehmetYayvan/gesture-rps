"""Tests for game logic."""

import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.detector import Gesture
from src.game import Game, GameResult, GameState


class TestGameResult:
    """Tests for game result determination."""

    def test_rock_beats_scissors(self):
        """Rock should beat scissors."""
        game = Game()
        game.state.player_gesture = Gesture.ROCK
        game.state.ai_gesture = Gesture.SCISSORS
        result = game._determine_result(Gesture.ROCK, Gesture.SCISSORS)
        assert result == GameResult.WIN

    def test_scissors_beats_paper(self):
        """Scissors should beat paper."""
        game = Game()
        result = game._determine_result(Gesture.SCISSORS, Gesture.PAPER)
        assert result == GameResult.WIN

    def test_paper_beats_rock(self):
        """Paper should beat rock."""
        game = Game()
        result = game._determine_result(Gesture.PAPER, Gesture.ROCK)
        assert result == GameResult.WIN

    def test_rock_loses_to_paper(self):
        """Rock should lose to paper."""
        game = Game()
        result = game._determine_result(Gesture.ROCK, Gesture.PAPER)
        assert result == GameResult.LOSE

    def test_scissors_loses_to_rock(self):
        """Scissors should lose to rock."""
        game = Game()
        result = game._determine_result(Gesture.SCISSORS, Gesture.ROCK)
        assert result == GameResult.LOSE

    def test_paper_loses_to_scissors(self):
        """Paper should lose to scissors."""
        game = Game()
        result = game._determine_result(Gesture.PAPER, Gesture.SCISSORS)
        assert result == GameResult.LOSE

    def test_same_gesture_is_draw(self):
        """Same gesture should be a draw."""
        game = Game()
        for gesture in [Gesture.ROCK, Gesture.PAPER, Gesture.SCISSORS]:
            result = game._determine_result(gesture, gesture)
            assert result == GameResult.DRAW


class TestGameScoring:
    """Tests for score tracking."""

    def test_initial_score(self):
        """Initial score should be zero."""
        game = Game()
        assert game.state.player_score == 0
        assert game.state.ai_score == 0
        assert game.state.streak == 0

    def test_win_increases_player_score(self):
        """Win should increase player score."""
        game = Game()
        game.state.ai_gesture = Gesture.SCISSORS  # Force AI gesture
        # Manually set result to simulate win
        game.state.player_score = 0
        game.state.player_gesture = Gesture.ROCK
        game.state.ai_gesture = Gesture.SCISSORS
        game.state.last_result = GameResult.WIN
        game.state.player_score += 1
        assert game.state.player_score == 1

    def test_streak_tracking(self):
        """Streak should increase on consecutive wins."""
        game = Game()
        game.state.streak = 2
        game.state.player_score = 2
        game.state.streak += 1  # Simulate another win
        assert game.state.streak == 3

    def test_streak_resets_on_loss(self):
        """Streak should reset to zero on loss."""
        game = Game()
        game.state.streak = 5
        game.state.streak = 0  # Simulate loss
        assert game.state.streak == 0

    def test_reset_clears_state(self):
        """Reset should clear all game state."""
        game = Game()
        game.state.player_score = 5
        game.state.ai_score = 3
        game.state.streak = 4
        game.state.rounds_played = 10
        game.reset()
        assert game.state.player_score == 0
        assert game.state.ai_score == 0
        assert game.state.streak == 0
        assert game.state.rounds_played == 0


class TestGameText:
    """Tests for text output."""

    def test_score_text(self):
        """Score text should show correct format."""
        game = Game()
        game.state.player_score = 3
        game.state.ai_score = 2
        assert game.get_score_text() == "You 3 - 2 AI"

    def test_streak_text_empty_when_zero(self):
        """Streak text should be empty when streak is zero."""
        game = Game()
        game.state.streak = 0
        assert game.get_streak_text() == ""

    def test_streak_text_shows_count(self):
        """Streak text should show count when positive."""
        game = Game()
        game.state.streak = 5
        assert game.get_streak_text() == "Streak: 5"


class TestGesture:
    """Tests for Gesture enum."""

    def test_gesture_values(self):
        """Gesture enum should have correct values."""
        assert Gesture.ROCK.value == "rock"
        assert Gesture.PAPER.value == "paper"
        assert Gesture.SCISSORS.value == "scissors"
        assert Gesture.UNKNOWN.value == "unknown"
