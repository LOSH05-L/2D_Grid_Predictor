# Neural World Model — Action-Conditioned 2D Grid Predictor

An interactive **Action-Conditioned Convolutional Neural Network (CNN)** that predicts future $64 \times 64 \times 3$ RGB game frames autoregressively from the last 4 frames and a discrete movement action (`UP`, `DOWN`, `LEFT`, `RIGHT`), deployed online with a dark glassmorphic HUD.

- **Live App:** [2dgridpredictor-jw5w8nhswcihzmh3gyujxx.streamlit.app](https://2dgridpredictor-jw5w8nhswcihzmh3gyujxx.streamlit.app/)

---

## Overview

Inspired by action-conditioned neural world models (such as GameNGen), this project trains a neural network to act as a learned visual transition model for a 2D grid environment:

- **Input State:** Stack of **4 historical RGB frames** (`12` channels at `64x64` resolution, normalized to `[0, 1]`) concatenated with **4 spatially broadcast action maps** (`16` total input channels).
- **Actions:** `0: UP`, `1: DOWN`, `2: LEFT`, `3: RIGHT`.
- **Output:** Next $64 \times 64 \times 3$ RGB frame logits passed through `torch.sigmoid` for frame visualization and fed back into the 4-frame sliding history buffer during autoregressive rollouts.
- **Training Objective:** `BCEWithLogitsLoss` with Adam optimizer (`lr=1e-3`).

---

## Environment & Progression

1. **Base GridWorld (`world_data.pt` / `world_cnn.pt`):** Single-player cyan block navigating an $8 \times 8$ cell grid (`64x64` pixel canvas with `8x8` blocks) around red wall obstacles.
2. **Goal GridWorld (`world_goal_data.pt` / `world_goal_cnn.pt`):** Adds a green goal block (`(0, 255, 0)`), demonstrating how random goal respawns introduce stochasticity that a deterministic pixel-loss CNN tends to average over.
3. **Cycling Goal GridWorld (`world_goal_cycle_data.pt` / `world_goal_cycle_cnn.pt`):** Cycles deterministically through a fixed sequence of valid goal coordinates when reached so the CNN can learn crisp goal transitions upon capture.

---

## Project Structure

```text
├── app.py                     # Streamlit HUD application & autoregressive inference loop
├── world_goal_cycle_cnn.pt    # Trained PyTorch model weights
├── requirements.txt           # Python dependencies for deployment
└── README.md                  # Project documentation
