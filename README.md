# Othello (Reversi) AI with Alpha-Beta Pruning

A Python implementation of the classic board game **Othello** (also known as Reversi). This project features an AI opponent capable of playing against a random agent or another AI using adversarial search algorithms.

## Features

- **Game Logic:** Complete implementation of Othello rules, including move validation and board flipping.
- **Minimax Algorithm:** Standard adversarial search for decision making.
- **Alpha-Beta Pruning:** Optimized search that significantly reduces node evaluation (metrics included in output).
- **Custom Heuristics:** The AI evaluates board states based on:
  - **Corner Control:** High value for capturing corners (stable discs).
  - **Mobility:** Maximizing available moves relative to the opponent.
  - **Disc Difference:** Current score advantage.

## How to Run

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/YOUR_USERNAME/Othello-AI-Python.git](https://github.com/YOUR_USERNAME/Othello-AI-Python.git)
   cd Othello-AI-Python