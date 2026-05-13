#include <iostream>
#include <iomanip>
#include <vector>
#include <random>
#include <algorithm>
#include <numeric>
#include <cmath>

#include "neural_net.h"
#include "cartpole.h"
#include "replay_buffer.h"

// ── Hyperparameters ──────────────────────────────────────────────────────────
static constexpr int    BUFFER_CAPACITY   = 10000;
static constexpr int    BATCH_SIZE        = 64;
static constexpr double GAMMA             = 0.99;   // discount factor
static constexpr double LR                = 1e-3;   // learning rate
static constexpr double EPS_START         = 1.0;    // initial exploration
static constexpr double EPS_END           = 0.01;   // minimum exploration
static constexpr double EPS_DECAY         = 0.995;  // per-episode decay
static constexpr int    TARGET_UPDATE     = 10;     // sync target net every N episodes
static constexpr int    WARMUP_STEPS      = 500;    // fill buffer before training
static constexpr int    MAX_EPISODES      = 600;
static constexpr int    SOLVE_SCORE       = 475;    // avg over last 10 episodes
// ────────────────────────────────────────────────────────────────────────────

int select_action(NeuralNet& net, const std::vector<double>& state,
                  double eps, std::mt19937& rng) {
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    if (uni(rng) < eps) {
        std::uniform_int_distribution<int> act(0, CartPole::action_size() - 1);
        return act(rng);
    }
    auto q = net.forward(state);
    return (int)(std::max_element(q.begin(), q.end()) - q.begin());
}

void train_step(NeuralNet& online_net, NeuralNet& target_net,
                ReplayBuffer& buf, double lr) {
    auto batch = buf.sample(BATCH_SIZE);

    double loss = 0.0;
    for (auto& t : batch) {
        // Current Q-values
        auto q_vals = online_net.forward(t.state);

        // Target Q-value for the taken action
        double target_q;
        if (t.done) {
            target_q = t.reward;
        } else {
            auto q_next = target_net.forward(t.next_state);
            double max_q = *std::max_element(q_next.begin(), q_next.end());
            target_q = t.reward + GAMMA * max_q;
        }

        // MSE gradient: 2*(q - target)/N  →  we use (q - target) and divide by batch outside
        std::vector<double> grad(CartPole::action_size(), 0.0);
        double err = q_vals[t.action] - target_q;
        grad[t.action] = err;   // dL/dQ = (Q - target)
        loss += err * err;

        online_net.backward(grad);
    }
    online_net.step(lr / BATCH_SIZE);  // average gradient over batch
    (void)loss;
}

int main() {
    std::mt19937 rng(42);
    CartPole env;
    ReplayBuffer buf(BUFFER_CAPACITY);

    // Build networks: 4 → 128 → 128 → 2
    NeuralNet online_net, target_net;
    online_net.build({ CartPole::obs_size(), 128, 128, CartPole::action_size() });
    target_net.build({ CartPole::obs_size(), 128, 128, CartPole::action_size() });
    target_net.copy_from(online_net);

    double eps = EPS_START;
    std::vector<double> episode_rewards;

    std::cout << std::fixed << std::setprecision(1);
    std::cout << "Episode | Score | Epsilon | Avg(last 10)\n";
    std::cout << "--------|-------|---------|-------------\n";

    for (int ep = 1; ep <= MAX_EPISODES; ep++) {
        auto state = env.reset();
        double total_reward = 0.0;
        bool done = false;

        while (!done) {
            int action = select_action(online_net, state, eps, rng);
            auto [next_state, reward, d] = env.step(action);
            done = d;
            total_reward += reward;

            buf.push({ state, action, reward, next_state, done });
            state = next_state;

            if (buf.size() >= WARMUP_STEPS)
                train_step(online_net, target_net, buf, LR);
        }

        episode_rewards.push_back(total_reward);
        eps = std::max(EPS_END, eps * EPS_DECAY);

        // Sync target network
        if (ep % TARGET_UPDATE == 0)
            target_net.copy_from(online_net);

        // Compute running average
        int window = std::min((int)episode_rewards.size(), 10);
        double avg = std::accumulate(
            episode_rewards.end() - window, episode_rewards.end(), 0.0) / window;

        // Print every 10 episodes
        if (ep % 10 == 0) {
            std::cout << std::setw(7) << ep    << " | "
                      << std::setw(5) << total_reward << " | "
                      << std::setw(7) << eps   << " | "
                      << std::setw(12) << avg  << "\n";
        }

        // Solved?
        if (avg >= SOLVE_SCORE && (int)episode_rewards.size() >= 10) {
            std::cout << "\n✓ Solved at episode " << ep
                      << " (avg score = " << avg << ")\n";
            break;
        }
    }

    std::cout << "\nFinal evaluation (10 episodes, no exploration):\n";
    double eval_total = 0.0;
    for (int i = 0; i < 10; i++) {
        auto s = env.reset();
        double r = 0;
        bool d = false;
        while (!d) {
            auto q = online_net.forward(s);
            int a = (int)(std::max_element(q.begin(), q.end()) - q.begin());
            auto res = env.step(a);
            s = res.obs;
            r += res.reward;
            d = res.done;
        }
        eval_total += r;
        std::cout << "  Eval episode " << i+1 << ": " << r << "\n";
    }
    std::cout << "Average: " << eval_total / 10.0 << "\n";

    return 0;
}
