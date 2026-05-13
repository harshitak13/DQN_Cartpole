#pragma once
#include <vector>
#include <deque>
#include <random>
#include <algorithm>

struct Transition {
    std::vector<double> state;
    int                 action;
    double              reward;
    std::vector<double> next_state;
    bool                done;
};

class ReplayBuffer {
public:
    int capacity;
    std::deque<Transition> buffer;
    std::mt19937 rng;

    explicit ReplayBuffer(int cap) : capacity(cap), rng(std::random_device{}()) {}

    void push(const Transition& t) {
        if ((int)buffer.size() >= capacity)
            buffer.pop_front();
        buffer.push_back(t);
    }

    std::vector<Transition> sample(int batch_size) {
        std::vector<int> indices(buffer.size());
        std::iota(indices.begin(), indices.end(), 0);
        std::shuffle(indices.begin(), indices.end(), rng);
        std::vector<Transition> batch;
        batch.reserve(batch_size);
        for (int i = 0; i < batch_size; i++)
            batch.push_back(buffer[indices[i]]);
        return batch;
    }

    int size() const { return (int)buffer.size(); }
};
