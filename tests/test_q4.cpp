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
