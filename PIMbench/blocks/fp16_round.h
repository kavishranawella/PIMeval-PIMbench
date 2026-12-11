#ifndef PIMBENCH_BLOCKS_FP16_ROUND_H
#define PIMBENCH_BLOCKS_FP16_ROUND_H

#include <cstdint>
#include <cstring>
#include <limits>

namespace blockbench {
// Host stage-boundary conversion only: IEEE binary32 -> binary16 -> binary32,
// round to nearest, ties to even. This does not emulate FP16 PIM arithmetic.
inline float roundToFP16(float value) {
    static_assert(sizeof(float) == sizeof(uint32_t) &&
                  std::numeric_limits<float>::is_iec559,
                  "FP16 rounding requires IEEE binary32 float");
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    uint32_t exponent = (bits >> 23) & 0xffu;
    const uint32_t fraction = bits & 0x7fffffu;
    uint32_t half = sign;
    if (exponent == 255) {
        half |= 0x7c00u;
        if (fraction != 0) {
            half |= (fraction >> 13) | 0x0200u; // quiet NaN, nonzero payload
        }
    } else if (exponent > 142) {
        half |= 0x7c00u; // overflow to infinity
    } else if (exponent >= 113) {
        uint32_t rounded = fraction + 0xfffu + ((fraction >> 13) & 1u);
        if (rounded >= 0x800000u) {
            rounded = 0;
            ++exponent;
        }
        half |= ((exponent - 112) << 10) | (rounded >> 13);
    } else if (exponent >= 102) {
        // Half subnormal or a value rounding to the smallest normal.
        const uint32_t significand = fraction | 0x800000u;
        const unsigned shift = 126 - exponent;
        uint32_t rounded = significand >> shift;
        const uint32_t remainder = significand & ((1u << shift) - 1u);
        const uint32_t midpoint = 1u << (shift - 1);
        if (remainder > midpoint || (remainder == midpoint && (rounded & 1u))) {
            ++rounded;
        }
        half |= rounded;
    } // Smaller magnitudes round to signed zero.

    uint32_t output = (half & 0x8000u) << 16;
    const uint32_t halfExponent = (half >> 10) & 0x1fu;
    uint32_t halfFraction = half & 0x03ffu;
    if (halfExponent == 31) {
        output |= 0x7f800000u | (halfFraction << 13);
    } else if (halfExponent != 0) {
        output |= ((halfExponent + 112) << 23) | (halfFraction << 13);
    } else if (halfFraction != 0) {
        uint32_t fullExponent = 113;
        while ((halfFraction & 0x0400u) == 0) {
            halfFraction <<= 1;
            --fullExponent;
        }
        output |= (fullExponent << 23) | ((halfFraction & 0x03ffu) << 13);
    }
    float result;
    std::memcpy(&result, &output, sizeof(result));
    return result;
}
} // namespace blockbench
#endif
