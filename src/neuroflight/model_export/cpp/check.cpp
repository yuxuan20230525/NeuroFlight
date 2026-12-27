// Build: c++ -std=c++17 -O2 -ffp-contract=off neuroflight_actor.cpp check.cpp -o check
// Usage: ./check < ../test_vectors/observations.bin > actions.bin
#include "neuroflight_actor.hpp"
#include <cstdio>
#include <chrono>
int main() {
    float observation[neuroflight::input_size], actions[neuroflight::output_size];
    using Clock = std::chrono::steady_clock;
    Clock::duration elapsed{};
    for (;;) {
        const auto n=std::fread(observation,1,sizeof observation,stdin);
        if (!n && std::feof(stdin)) {
            std::fprintf(stderr, "%.9g", std::chrono::duration<double, std::micro>(elapsed).count());
            return 0;
        }
        const auto start=Clock::now();
        if (n!=sizeof observation || !neuroflight::predict(observation,actions)) return 1;
        elapsed+=Clock::now()-start;
        if (std::fwrite(actions,1,sizeof actions,stdout)!=sizeof actions) return 2;
    }
}
