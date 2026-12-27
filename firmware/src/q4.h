#pragma once

#include <cstdint>
#include <cmath>

// SHRKLM1 stores the even column in the low nibble. Every matrix row starts
// on a word boundary, including the short 64- and 96-column groups.
namespace shrike {

// XOR converts two's complement nibbles to unsigned values biased by 8.
// Subtract 8 * sum(activations) once per group, shared by every output row.
inline int32_t q4_bias(const int16_t *x, uint32_t count) {
    int32_t sum = 0;
    for (uint32_t i = 0; i < count; ++i) sum += x[i];
    return -8 * sum;
}

// Only use aligned word loads from the instruction flash mapping. Keep two
// independent sums and sign-extended activations for the Xtensa integer MACs.
inline __attribute__((always_inline)) int32_t dot_q4(
    const volatile uint32_t *weights, const int16_t *x, uint32_t count, int32_t bias
) {
    int32_t a = bias, b = 0;
    for (uint32_t i = 0; i < count; i += 8) {
        const uint32_t w = *weights++ ^ 0x88888888u;
        a += static_cast<int32_t>( w        & 15) * x[i];
        b += static_cast<int32_t>((w >>  4) & 15) * x[i + 1];
        a += static_cast<int32_t>((w >>  8) & 15) * x[i + 2];
        b += static_cast<int32_t>((w >> 12) & 15) * x[i + 3];
        a += static_cast<int32_t>((w >> 16) & 15) * x[i + 4];
        b += static_cast<int32_t>((w >> 20) & 15) * x[i + 5];
        a += static_cast<int32_t>((w >> 24) & 15) * x[i + 6];
        b += static_cast<int32_t>( w >> 28      ) * x[i + 7];
    }
    return a + b;
}

// Round the norm up, including if sqrtf rounded just below an integer.
// Inputs are at most 64 * 127^2, so all square checks fit in uint32_t.
inline int32_t norm_ceiling(uint32_t squares) {
    const uint32_t root = static_cast<uint32_t>(sqrtf(static_cast<float>(squares)));
    return static_cast<int32_t>(root + (root * root < squares));
}

inline int32_t norm_q4_64(const volatile uint32_t *weights) {
    uint32_t squares = 0;
    for (uint32_t i = 0; i < 8; ++i) {
        const uint32_t w = weights[i] ^ 0x88888888u;
        for (uint32_t n = 0; n < 8; ++n) {
            const int v = static_cast<int>((w >> (4 * n)) & 15u) - 8;
            squares += v * v;
        }
    }
    return norm_ceiling(squares);
}

inline int32_t norm_input_64(const int16_t *x) {
    uint32_t squares = 0;
    for (uint32_t i = 0; i < 64; ++i) squares += x[i] * x[i];
    return norm_ceiling(squares);
}

}  // namespace shrike
