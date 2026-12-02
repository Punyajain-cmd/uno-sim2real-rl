# Uno Sim2Real RL: Obstacle Avoidance with a Tiny int8 Policy

Sim-to-real reinforcement learning for obstacle avoidance on a low-cost differential-drive robot (Arduino Uno, L298N, HC-SR04 ultrasonic sensor, one 20-slot wheel encoder). The trained policy is quantized to int8 and runs on the Uno itself.

Work in progress, targeting IROS 2027.

## Layout
- `firmware/logger/`: Arduino logging firmware (sensor and encoder logs for system ID)
- `sim/`: Python 2D simulator of the robot and sensor
- `env/`: Gymnasium environment
- `train/`: PPO training
- `export/`: int8 quantization and export to C for the Uno
- `tests/`: tests

Related: [nav2-with-college-lab-parts](https://github.com/Punyajain-cmd/nav2-with-college-lab-parts) (same robot, ROS 2 / Nav2 stack).
