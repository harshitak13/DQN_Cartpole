#pragma once
#include <vector>
#include <random>
#include <cmath>
#include <cassert>

// A simple fully-connected neural network
// Supports ReLU hidden layers + linear output layer
class NeuralNet {
public:
    struct Layer {
        std::vector<std::vector<double>> W; // [out][in]
        std::vector<double>              b; // [out]
        std::vector<std::vector<double>> dW;
        std::vector<double>              db;
        int in_size, out_size;
    };

    std::vector<Layer> layers;
    std::mt19937 rng;

    NeuralNet() : rng(42) {}

    // sizes = {input, hidden1, hidden2, ..., output}
    void build(const std::vector<int>& sizes) {
        layers.clear();
        for (int i = 0; i + 1 < (int)sizes.size(); i++) {
            Layer l;
            l.in_size  = sizes[i];
            l.out_size = sizes[i + 1];
            // He initialisation
            double std_dev = std::sqrt(2.0 / l.in_size);
            std::normal_distribution<double> dist(0.0, std_dev);
            l.W.assign(l.out_size, std::vector<double>(l.in_size));
            l.b.assign(l.out_size, 0.0);
            l.dW.assign(l.out_size, std::vector<double>(l.in_size, 0.0));
            l.db.assign(l.out_size, 0.0);
            for (auto& row : l.W)
                for (auto& w : row)
                    w = dist(rng);
            layers.push_back(std::move(l));
        }
    }

    // Forward pass; returns output vector
    // Caches activations for backprop
    std::vector<double> forward(const std::vector<double>& input) {
        cache_inputs.clear();
        cache_pre.clear();
        std::vector<double> x = input;
        for (int li = 0; li < (int)layers.size(); li++) {
            cache_inputs.push_back(x);
            auto& l = layers[li];
            std::vector<double> pre(l.out_size, 0.0);
            for (int o = 0; o < l.out_size; o++) {
                pre[o] = l.b[o];
                for (int i = 0; i < l.in_size; i++)
                    pre[o] += l.W[o][i] * x[i];
            }
            cache_pre.push_back(pre);
            // ReLU on all but last layer (linear output)
            bool last = (li == (int)layers.size() - 1);
            x = last ? pre : relu(pre);
        }
        return x;
    }

    // Backprop given output gradient (dL/dy for each output neuron)
    void backward(const std::vector<double>& grad_out) {
        assert(!cache_inputs.empty());
        std::vector<double> delta = grad_out;
        for (int li = (int)layers.size() - 1; li >= 0; li--) {
            auto& l = layers[li];
            bool last = (li == (int)layers.size() - 1);
            // Apply ReLU derivative (skip for output layer)
            if (!last) {
                for (int o = 0; o < l.out_size; o++)
                    if (cache_pre[li][o] <= 0) delta[o] = 0.0;
            }
            // Accumulate gradients
            for (int o = 0; o < l.out_size; o++) {
                l.db[o] += delta[o];
                for (int i = 0; i < l.in_size; i++)
                    l.dW[o][i] += delta[o] * cache_inputs[li][i];
            }
            // Propagate delta to previous layer
            if (li > 0) {
                std::vector<double> new_delta(l.in_size, 0.0);
                for (int i = 0; i < l.in_size; i++)
                    for (int o = 0; o < l.out_size; o++)
                        new_delta[i] += l.W[o][i] * delta[o];
                delta = new_delta;
            }
        }
    }

    // SGD update and zero gradients
    void step(double lr) {
        for (auto& l : layers) {
            for (int o = 0; o < l.out_size; o++) {
                l.b[o] -= lr * l.db[o];
                l.db[o] = 0.0;
                for (int i = 0; i < l.in_size; i++) {
                    l.W[o][i] -= lr * l.dW[o][i];
                    l.dW[o][i] = 0.0;
                }
            }
        }
    }

    // Copy weights from another network (for target network sync)
    void copy_from(const NeuralNet& src) {
        assert(layers.size() == src.layers.size());
        for (int li = 0; li < (int)layers.size(); li++) {
            layers[li].W = src.layers[li].W;
            layers[li].b = src.layers[li].b;
        }
    }

private:
    std::vector<std::vector<double>> cache_inputs;
    std::vector<std::vector<double>> cache_pre;

    static std::vector<double> relu(const std::vector<double>& x) {
        std::vector<double> out(x.size());
        for (size_t i = 0; i < x.size(); i++)
            out[i] = x[i] > 0 ? x[i] : 0.0;
        return out;
    }
};
