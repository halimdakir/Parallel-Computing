#ifndef CUDA_LAB_GAUSS_JORDAN_HPP
#define CUDA_LAB_GAUSS_JORDAN_HPP

#include "../common.hpp"
#include <algorithm>
#include <climits>
#include <cmath>
#include <random>
#include <vector>

struct LinearSystem {
    int size = 0;
    std::vector<double> matrix;
    std::vector<double> rhs;
};

using Reduce = Timing (*)(LinearSystem &);

inline LinearSystem make_system(int size, const std::string &init, int maximum, int seed)
{
    LinearSystem system{size, std::vector<double>(static_cast<std::size_t>(size) * size),
                        std::vector<double>(size, 2.0)};
    std::mt19937 generator(static_cast<unsigned>(seed));
    for (int row = 0; row < size; ++row) {
        for (int column = 0; column < size; ++column) {
            double value = row == column ? 5.0 : 2.0;
            if (init == "rand")
                value = static_cast<double>(generator() % maximum) + (row == column ? 5.0 : 1.0);
            system.matrix[row * size + column] = value;
        }
    }
    if (init == "singular")
        std::fill_n(system.matrix.end() - size, size, 0.0);
    return system;
}

inline void print_system(const LinearSystem &system, const char *vector_label)
{
    std::cout << std::setprecision(17) << "Matrix A:\n";
    for (int row = 0; row < system.size; ++row) {
        for (int column = 0; column < system.size; ++column)
            std::cout << (column ? " " : "") << system.matrix[row * system.size + column];
        std::cout << '\n';
    }
    std::cout << vector_label << ":\n";
    for (double value : system.rhs)
        std::cout << value << '\n';
}

inline void verify_solution(const LinearSystem &original, const LinearSystem &reduced)
{
    constexpr long double tolerance = 1e-10L;
    long double matrix_norm = 0, rhs_norm = 0, solution_norm = 0, residual_norm = 0;

    for (double value : reduced.rhs) {
        if (!std::isfinite(value))
            throw std::runtime_error("The solution contains a non-finite value");
        solution_norm = std::max(solution_norm, std::abs(static_cast<long double>(value)));
    }

    const int size = original.size;
    for (int row = 0; row < size; ++row) {
        long double row_sum = 0, product = 0;
        for (int column = 0; column < size; ++column) {
            const int index = row * size + column;
            const double identity_value = row == column ? 1.0 : 0.0;
            if (!std::isfinite(reduced.matrix[index]) ||
                std::abs(reduced.matrix[index] - identity_value) > tolerance)
                throw std::runtime_error("Reduced matrix differs from the identity");

            const long double coefficient = original.matrix[index];
            row_sum += std::abs(coefficient);
            product += coefficient * reduced.rhs[column];
        }
        matrix_norm = std::max(matrix_norm, row_sum);
        rhs_norm = std::max(rhs_norm, std::abs(static_cast<long double>(original.rhs[row])));
        residual_norm = std::max(residual_norm, std::abs(product - original.rhs[row]));
    }

    const long double residual = residual_norm / (matrix_norm * solution_norm + rhs_norm);
    if (!std::isfinite(residual) || residual > tolerance)
        throw std::runtime_error("Scaled residual exceeds the verification tolerance");
    std::cout << std::scientific << std::setprecision(6)
              << "Scaled residual: " << residual << '\n';
}

inline int gauss_jordan_main(int argc, char **argv, Reduce reduce)
{
    try {
        int size = 2048, maximum = 15, seed = 1, print = 0;
        bool verify = false;
        std::string init = "fast";
        for (int i = 1; i < argc; ++i) {
            const std::string option = argv[i];
            if (option == "-h" || option == "-u") {
                std::cout << "Usage: " << argv[0]
                          << " [-n size] [-I fast|rand|singular] [-m max] [-s seed] [-P 0|1] [-c]\n";
                return EXIT_SUCCESS;
            }
            if (option == "-D") {
                std::cout << "Defaults: -n 2048 -I fast -m 15 -s 1 -P 0\n";
                return EXIT_SUCCESS;
            }
            if (option == "-c") {
                verify = true;
                continue;
            }

            if (++i == argc)
                throw std::invalid_argument("Missing value for " + option);
            const char *value = argv[i];
            if (option == "-n")
                size = parse_integer(value, 1, 4096);
            else if (option == "-m")
                maximum = parse_integer(value, 1, INT_MAX);
            else if (option == "-s")
                seed = parse_integer(value, 0, INT_MAX);
            else if (option == "-P")
                print = parse_integer(value, 0, 1);
            else if (option == "-I")
                init = value;
            else
                throw std::invalid_argument("Unknown option: " + option);
        }
        if (init != "fast" && init != "rand" && init != "singular")
            throw std::invalid_argument("Unknown initializer: " + init);

        LinearSystem system = make_system(size, init, maximum, seed);
        const LinearSystem original = verify ? system : LinearSystem{};
        if (print)
            print_system(system, "Vector b");

        const Timing timing = reduce(system);

        if (verify)
            verify_solution(original, system);
        if (print)
            print_system(system, "Vector y");
        print_timing(timing);
        return EXIT_SUCCESS;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}

#endif
