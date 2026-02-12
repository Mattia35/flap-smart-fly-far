# Flap Smart Fly Far

Flap Smart Fly Far is an academic machine learning project focused on the development of an autonomous agent capable of playing Flappy Bird using Reinforcement Learning combined with Computer Vision.

The agent learns directly from raw visual input, extracting meaningful features from game frames through an object detection model and using them to make real-time decisions via a Deep Q-Network (DQN). Despite the simplicity of the game environment, the project serves as a solid benchmark for perception-driven decision-making systems.

## Project Overview

The project integrates two main components:
* Computer Vision (CV) for object detection
* Reinforcement Learning (RL) for decision making

The system processes each game frame, detects relevant objects (bird and pipes), builds a compact state representation, and selects the optimal action (flap or do nothing) to maximize the long-term reward.

The final trained agent is able to consistently achieve scores above 100 pipes, demonstrating effective learning and policy convergence.

## Environment
* Game: Flappy Bird
* Framework: FlapPyBird￼ (customized)
* Graphics: Pygame

The environment was modified to:
* Remove start/end screens
* Automatically restart after each failure
* Allow uninterrupted training loops
* Provide access to raw game frames for perception

## Computer Vision Module

To avoid feeding high-dimensional raw pixels directly into the RL agent, the project employs an object detection pipeline.

Object Detection Model
* Architecture: SSD300
* Backbone: VGG16 (pre-trained on ImageNet)
* Framework: PyTorch
* Post-processing: Non-Maximum Suppression (NMS)

The model detects:
* The bird
* The upper and lower pipes

Each frame is:
* Captured directly from the game surface
* Resized to 300×300
* Normalized and converted to tensors

The output consists of bounding boxes, class labels, and confidence scores, which are used to build the state representation for the RL agent.

### Dataset
* Total images: 2995
* Annotation tool: Roboflow

Dataset split:
* 80% Training
* 10% Validation
* 10% Test

The dataset includes:
* Day and night backgrounds
* Different bird and pipe colors
* All possible in-game scenarios

No artificial augmentation was applied, as transformations like flips or rotations would generate unrealistic game states.

### CV Training Results
* Epochs: 120
* Batch size: 8
* Loss: MultiBoxLoss
* mAP: ≈ 1.0

The model converges quickly, with stable training and validation loss and excellent generalization.

## Reinforcement Learning Module

### Learning Algorithm
* Algorithm: Deep Q-Network (DQN)
* Action space:
* 0 → Do nothing
* 1 → Flap

### Network Architecture
* Input: State vector derived from object detection
* Hidden layers: 2 fully connected layers (128 neurons, ReLU)
* Output: Q-values for each action

Two networks are used:
* Main Q-network
* Target network (periodically synchronized)

### Training Setup
* Replay buffer size: 50,000
* Batch size: 32 / 64
* Learning rate: 5e-4
* Discount factor (γ): 0.99
* Epsilon-greedy exploration:
  * ε starts at 1.0
  * Decays to 0.01
* Target network update: every 350 steps
* Optimizer: Adam
* Loss function: Smooth L1 Loss

## Results
* Initial episodes show unstable rewards and low scores
* Performance steadily improves with training
* Final policy achieves scores above 100 pipes
* Behavior remains robust despite inherent RL variability

These results confirm the effectiveness of combining RL + CV for visually driven control tasks.

## Running the Main Program

To run the project and start Flappy Bird with the trained AI agent, execute the main entry point:
```bash
python main.py
```
Before running the program, make sure that:
* All required Python dependencies are installed
* The trained model files (e.g. best_model.pth) are present in the expected directories
* Git LFS has been correctly initialized if the model is tracked with LFS

If everything is set up correctly, the program will:
* Launch the Flappy Bird game environment
* Load the pre-trained object detection and reinforcement learning models
* Let the agent play the game autonomously in real time

The game window will open automatically.
Closing the window will terminate the execution.
