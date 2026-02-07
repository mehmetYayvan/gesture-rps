# Gesture Rock Paper Scissors

Play Rock Paper Scissors using hand gestures detected via webcam.

## Features

- Real-time hand gesture detection using MediaPipe
- Play against AI opponent
- Score tracking with win streaks
- Simple controls

## Installation

```bash
cd gesture-rps
pip install -r requirements.txt
```

## Usage

```bash
python src/main.py
```

### Controls

- **SPACE** - Start a round
- **Q** - Quit game

### Gestures

- **Rock** - Closed fist
- **Paper** - Open hand, all fingers extended
- **Scissors** - Index and middle finger extended

## Tech Stack

- Python 3.10+
- OpenCV (webcam capture and display)
- MediaPipe (hand landmark detection)
