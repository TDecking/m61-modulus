//! Version for WebAssembly with 128-bit SIMD.

use core::arch::wasm32::*;

use super::two_lanes::make_two_lane_version;

#[inline(always)]
fn splat(x: u64) -> v128 {
    u64x2_splat(x)
}

#[inline(always)]
fn new(lo: u64, hi: u64) -> v128 {
    u64x2(lo, hi)
}

#[inline(always)]
fn to_arr(x: v128) -> [u64; 2] {
    [u64x2_extract_lane::<0>(x), u64x2_extract_lane::<1>(x)]
}

make_two_lane_version! {
    "simd128",
    v128,
    v128_and,
    u64x2_add,
    u64x2_shl,
    u64x2_shr,
}
