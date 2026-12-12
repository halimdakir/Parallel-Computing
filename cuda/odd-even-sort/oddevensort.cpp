/* Sequential odd-even transposition sort reference. */
#include "odd_even.hpp"

static Timing sort_serial(std::vector<int> &items, const SortOptions &)
{
    const auto start = Clock::now();
    for (std::size_t phase = 0; phase < items.size(); ++phase) {
        const std::size_t parity = 1 - (phase & 1);
        for (std::size_t left = parity; left + 1 < items.size(); left += 2) {
            if (items[left] > items[left + 1])
                std::swap(items[left], items[left + 1]);
        }
    }
    return {elapsed_since(start)};
}

int main(int argc, char **argv)
{
    return sort_main(argc, argv, sort_serial, false, false);
}
