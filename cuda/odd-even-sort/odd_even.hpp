#ifndef CUDA_LAB_ODD_EVEN_HPP
#define CUDA_LAB_ODD_EVEN_HPP

#include "../common.hpp"
#include <algorithm>
#include <climits>
#include <random>
#include <vector>

struct SortOptions {
    int size = 524288;
    int seed = 1;
    int threads = 1024;
    int blocks = 0;
    std::string pattern = "rand";
    bool verify = false;
};

using Sort = Timing (*)(std::vector<int> &, const SortOptions &);

inline int sort_main(int argc, char **argv, Sort sort, bool use_gpu, bool multi_block)
{
    try {
        SortOptions options;
        for (int i = 1; i < argc; ++i) {
            const std::string option = argv[i];
            if (option == "-h") {
                std::cout << "Usage: " << argv[0]
                          << " [-n items] [-s seed] [-I rand|sorted|reverse|equal] [-c]"
                          << (use_gpu ? " [-b threads]" : "")
                          << (multi_block ? " [-g blocks]" : "") << '\n';
                return EXIT_SUCCESS;
            }
            if (option == "-c") {
                options.verify = true;
                continue;
            }
            if (++i == argc)
                throw std::invalid_argument("Missing value for " + option);
            const char *value = argv[i];
            if (option == "-n")
                options.size = parse_integer(value, 0, INT_MAX);
            else if (option == "-s")
                options.seed = parse_integer(value, 0, INT_MAX);
            else if (option == "-b" && use_gpu)
                options.threads = parse_integer(value, 1, INT_MAX);
            else if (option == "-g" && multi_block)
                options.blocks = parse_integer(value, 1, INT_MAX);
            else if (option == "-I")
                options.pattern = value;
            else
                throw std::invalid_argument("Unknown option: " + option);
        }
        if (options.pattern != "rand" && options.pattern != "sorted" &&
            options.pattern != "reverse" && options.pattern != "equal")
            throw std::invalid_argument("Unknown input pattern: " + options.pattern);

        std::mt19937 generator(static_cast<unsigned>(options.seed));
        std::vector<int> items(static_cast<std::size_t>(options.size));
        for (int index = 0; index < options.size; ++index) {
            if (options.pattern == "rand")
                items[index] = static_cast<int>(generator() & INT_MAX);
            else if (options.pattern == "sorted")
                items[index] = index;
            else if (options.pattern == "reverse")
                items[index] = options.size - index;
            else
                items[index] = 1;
        }

        auto reference = options.verify ? items : std::vector<int>{};
        if (options.verify)
            std::sort(reference.begin(), reference.end());
        const Timing timing = sort(items, options);
        if (!std::is_sorted(items.begin(), items.end()) || (options.verify && items != reference))
            throw std::runtime_error("Sort verification failed");

        print_timing(timing);
        std::cout << "Sorted: yes\n";
        return EXIT_SUCCESS;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}

#endif
