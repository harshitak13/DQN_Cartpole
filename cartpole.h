#pragma once
#include <vector>
#include <cmath>
#include <random>

// CartPole-v1 physics (matches OpenAI Gym)
// State: [cart_pos, cart_vel, pole_angle, pole_angular_vel]
// Actions: 0 = push left, 1 = push right
class CartPole {
public:
    static constexpr double GRAVITY        = 9.8;
    static constexpr double CART_MASS      = 1.0;
    static constexpr double POLE_MASS      = 0.1;
    static constexpr double TOTAL_MASS     = CART_MASS + POLE_MASS;
    static constexpr double HALF_POLE_LEN  = 0.5;
    static constexpr double POLE_MASS_LEN  = POLE_MASS * HALF_POLE_LEN;
    static constexpr double FORCE_MAG      = 10.0;
    static constexpr double TAU            = 0.02; // seconds per step
    static constexpr double THETA_THRESH   = 12.0 * M_PI / 180.0; // ~12 degrees
    static constexpr double X_THRESH       = 2.4;
    static constexpr int    MAX_STEPS      = 500;

    double x, x_dot, theta, theta_dot;
    int    step_count;
    std::mt19937 rng;
    std::uniform_real_distribution<double> init_dist;

    CartPole() : rng(std::random_device{}()), init_dist(-0.05, 0.05) {}

    std::vector<double> reset() {
        x         = init_dist(rng);
        x_dot     = init_dist(rng);
        theta     = init_dist(rng);
        theta_dot = init_dist(rng);
        step_count = 0;
        return state();
    }

    // Returns {next_state, reward, done}
    struct StepResult {
        std::vector<double> obs;
        double reward;
        bool   done;
    };

    StepResult step(int action) {
        double force = (action == 1) ? FORCE_MAG : -FORCE_MAG;
        double cos_t = std::cos(theta);
        double sin_t = std::sin(theta);

        double tmp = (force + POLE_MASS_LEN * theta_dot * theta_dot * sin_t) / TOTAL_MASS;
        double theta_acc = (GRAVITY * sin_t - cos_t * tmp)
                         / (HALF_POLE_LEN * (4.0/3.0 - POLE_MASS * cos_t * cos_t / TOTAL_MASS));
        double x_acc = tmp - POLE_MASS_LEN * theta_acc * cos_t / TOTAL_MASS;

        x         += TAU * x_dot;
        x_dot     += TAU * x_acc;
        theta     += TAU * theta_dot;
        theta_dot += TAU * theta_acc;
        step_count++;

        bool done = std::abs(x)     > X_THRESH
                 || std::abs(theta) > THETA_THRESH
                 || step_count     >= MAX_STEPS;

        return { state(), 1.0, done };
    }

    std::vector<double> state() const {
        return { x, x_dot, theta, theta_dot };
    }

    static int obs_size()    { return 4; }
    static int action_size() { return 2; }
};
