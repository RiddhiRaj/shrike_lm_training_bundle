#include "q4.h"

#include <cassert>
#include <cstdio>
#include <random>

int main() {
    std::mt19937 rng(17);
    int16_t x[384];
    uint32_t words[384 / 8];
    for (unsigned width : {64u, 96u, 128u, 192u, 384u}) {
        for (unsigned trial = 0; trial < 2000; ++trial) {
            for (auto &w : words)
                w = trial < 32 ? (trial % 16) * 0x11111111u : rng();
            for (auto &v : x)
                v = trial < 32 ? (trial < 16 ? -127 : 127) : int(rng() % 255) - 127;
            if (width == 192) {
                const int32_t bias = shrike::q4_bias(x, 128);
                const int32_t full = shrike::dot_q4(words, x, 128, bias);
                for (unsigned k = 8; k <= 64; k += 8) {
                    const int32_t block_bias = shrike::q4_bias(x + k, 64);
                    const auto left = shrike::dot_q4(words, x, k, bias - block_bias);
                    const auto right = shrike::dot_q4(words + k/8 + 8, x + k + 64, 64 - k, 0);
                    const auto block = shrike::dot_q4(words + k/8, x + k, 64, block_bias);
                    const auto bound = shrike::norm_input_64(x + k) * shrike::norm_q4_64(words + k/8);
                    assert(left + block + right == full);
                    assert(block <= bound && block >= -bound);
                }
            }
            for (unsigned base = 0; base < width; base += 128) {
                unsigned count = width - base < 128 ? width - base : 128;
                int32_t expected = 0;
                for (unsigned i = base; i < base + count; ++i) {
                    int nibble = (words[i / 8] >> (4 * (i % 8))) & 15;
                    expected += (nibble < 8 ? nibble : nibble - 16) * x[i];
                }
                int32_t bias = shrike::q4_bias(x + base, count);
                assert(shrike::dot_q4(words + base / 8, x + base, count, bias) == expected);
            }
        }
    }
    std::puts("Packed INT4 dot products match the scalar reference.");
}
