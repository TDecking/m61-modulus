//! Version for ARM processors with NEON.

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;
#[cfg(target_arch = "arm")]
use core::arch::arm::*;

use super::two_lanes::make_two_lane_version;

#[inline(always)]
unsafe fn splat(x: u64) -> uint64x2_t {
    vdupq_n_u64(x)
}

#[inline(always)]
unsafe fn new(lo: u64, hi: u64) -> uint64x2_t {
    vsetq_lane_u64::<1>(hi, vdupq_n_u64(lo))
}

#[inline(always)]
unsafe fn to_arr(x: uint64x2_t) -> [u64; 2] {
    [vgetq_lane_u64::<0>(x), vgetq_lane_u64::<1>(x)]
}

make_two_lane_version! {
    "neon",
    uint64x2_t,
    vandq_u64,
    vaddq_u64,
    vshlq_n_u64,
    vshrq_n_u64,
}
