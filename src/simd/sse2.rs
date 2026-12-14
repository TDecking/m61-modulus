//! Version for x86 processors with SSE2.

#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use super::two_lanes::make_two_lane_version;

#[inline(always)]
unsafe fn splat(x: u64) -> __m128i {
    _mm_set1_epi64x(x as i64)
}

#[inline(always)]
unsafe fn new(lo: u64, hi: u64) -> __m128i {
    _mm_set_epi64x(hi as i64, lo as i64)
}

#[inline(always)]
unsafe fn to_arr(x: __m128i) -> [u64; 2] {
    [
        _mm_cvtsi128_si64x(x) as u64,
        _mm_cvtsi128_si64x(_mm_shuffle_epi32::<0xee>(x)) as u64,
    ]
}

make_two_lane_version! {
    "sse2",
    __m128i,
    _mm_and_si128,
    _mm_add_epi64,
    _mm_slli_epi64,
    _mm_srli_epi64,
}
