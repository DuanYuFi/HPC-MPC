"""Enclose fxp18 polynomial and stochastic-truncation error on positive inputs.

The interval calculation is integer exact through the polynomial accumulator.
The final error estimates use double precision with the reported values
rounded outwards. This models the approximation, not the security of ABY3.
"""
import math
import struct

S = 1 << 18


def encode_f32(value):
    return int(struct.unpack("f", struct.pack("f", value))[0] * S)


def ceil_div(n, d):
    return -((-n) // d)


# Math.cc forms powers as u^2, u^3=u*u^2, u^4=u^2*u^2.
# TruncPrSp may round to either adjacent integer at each nonintegral product.
def polynomial_interval(u):
    sq = (u*u // S, ceil_div(u*u, S))
    cube = (u*sq[0] // S, ceil_div(u*sq[1], S))
    fourth = (sq[0]**2 // S, ceil_div(sq[1]**2, S))
    lo = hi = 0
    for (a, b), c in zip(((u, u), sq, cube, fourth), COEFF):
        lo += min(a*c, b*c)
        hi += max(a*c, b*c)
        assert max(abs(lo), abs(hi)) < 1 << 62
    return lo // S + OFFSET, ceil_div(hi, S) + OFFSET


COEFF = tuple(map(encode_f32, (-15.47994394, 38.4714796, -49.86605845, 26.02942339)))
OFFSET = encode_f32(4.14285016)

if __name__ == "__main__":
    lowest, highest = math.inf, 0
    for u in range(S//4, S//2 + 1):
        lo, hi = polynomial_interval(u)
        assert 0 < lo <= hi and hi * (724 << 17) < 1 << 62
        # Prior to stochastic normalization, t lies within one LSB of u.
        lower_t = max(.25, (u-1) / S)
        upper_t = min(.5, (u+1) / S)
        lowest = min(lowest, lo/S * math.sqrt(lower_t))
        highest = max(highest, hi/S * math.sqrt(upper_t))
    # For odd exponents compensation is quantized by 724/(512 sqrt(2)).
    # Final truncation adds <1 encoded unit error in either direction.
    before_final = max(1 - lowest * 724 / (512 * math.sqrt(2)), highest - 1)
    for max_input in (1, 1024, 1 << 17):
        bound = before_final + math.sqrt(max_input) / S
        print(f"0 < x <= {max_input} (raw X < 2^35): "
              f"relative error <= {math.ceil(bound*1e7)/1e5:.5f}%")
