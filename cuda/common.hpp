#ifndef CUDA_LAB_COMMON_HPP
#define CUDA_LAB_COMMON_HPP

#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

using Clock = std::chrono::steady_clock;

struct Timing {
    double wall;
    double device = -1;
};

inline double elapsed_since(Clock::time_point start)
{
    return std::chrono::duration<double>(Clock::now() - start).count();
}

inline void print_timing(Timing timing)
{
    std::cout << std::fixed << std::setprecision(9)
              << "Wall seconds: " << timing.wall << '\n';
    if (timing.device >= 0)
        std::cout << "Device stream seconds: " << timing.device << '\n';
}

inline int parse_integer(const char *text, int minimum, int maximum)
{
    char *end = nullptr;
    errno = 0;
    const long value = std::strtol(text, &end, 10);
    if (errno || end == text || *end != '\0' || value < minimum || value > maximum)
        throw std::invalid_argument("Invalid integer: " + std::string(text));
    return static_cast<int>(value);
}

#endif
