# Tracking a Moving Object Through Noise: Kalman Filters from Scratch

A sensor reports where an object is, but every reading is noisy. **How do you recover the true trajectory?** The Kalman filter is the classic answer: combine what physics predicts with what the sensor says, and weigh each by how much you trust it. This project implements three versions from scratch with NumPy and shows what each one adds.

## The three estimators

### 1. Linear Kalman filter
The object moves in 2D and the state holds **position, velocity and acceleration** in x and y. Every step has two parts:

- **Predict:** push the state forward with the motion model and let the uncertainty grow.
- **Update:** compare the prediction with the noisy position measurement and correct the state in proportion to the **Kalman gain**. When the sensor is trusted more than the model, the gain is large; when the model is trusted more, the gain is small.

The result is a smooth trajectory that hugs the truth much closer than the raw measurements.

### 2. Fixed-lag smoothing
A filter may only use the *past*. A **smoother** may also look a few steps into the *future* before committing to an estimate for time t. Using a window of lag 5, estimates are refined with the measurements that came after them. The trade-off is built in: **a longer lag gives smoother results but reacts later** to genuine changes in motion, while a shorter lag is more responsive but noisier.

### 3. Extended Kalman filter (EKF) for a unicycle model
Real motion is rarely linear. A unicycle-style vehicle has state (x, y, heading θ, speed v), and its position update depends on `sin θ` and `cos θ`. The plain Kalman filter assumes linear dynamics and cannot handle this. The EKF **linearises the model around the current estimate** using Jacobians at every step, so Kalman-style updates work for non-linear systems.

## Experiments

- Ground truth against noisy observations
- Filtered against smoothed trajectories
- EKF tracking on the unicycle model
- Sensitivity to different measurement-noise levels

## What the results show

- The Kalman filter removes most of the measurement noise.
- Fixed-lag smoothing further improves stability, at the price of a small delay.
- The EKF is needed whenever the dynamics are non-linear; the linear filter would drift away.
- Higher measurement noise leads to wider uncertainty and slower convergence of the estimates.
- Getting the **model structure** right matters more than having clean data: a good motion model lets the filter ignore a lot of noise.

## What you can take from this

Filtering is the principled way to fuse a prediction with a measurement, and it shows up everywhere: GPS and inertial navigation, robot localisation, object tracking in video. The step from KF to EKF is also the template for handling non-linearity in all of those systems.

## Files

- `solution.py`: the Kalman filter, fixed-lag smoother, EKF and the experiments
- `data.zip`: the noisy observations
