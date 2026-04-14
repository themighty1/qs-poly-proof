//! GF(2^64) field element.
//!
//! Uses the irreducible polynomial p(x) = x^64 + x^4 + x^3 + x + 1.

use std::fmt::Debug;
use std::ops::BitXor;

#[cfg(feature = "profile-count")]
use std::sync::atomic::{AtomicU64, Ordering};

/// Global counter for GF(2^64) multiplications (for profiling).
///
/// Only present when the `profile-count` feature is enabled. Off by default
/// so tests and benches don't pay the per-mul atomic RMW cost.
#[cfg(feature = "profile-count")]
pub static GFMUL_COUNT: AtomicU64 = AtomicU64::new(0);

use serde::{Deserialize, Serialize};

use crate::{ExtField, SubfieldOf};

/// An element of GF(2^64), represented as a `u64`.
///
/// Field arithmetic uses the irreducible polynomial
/// p(x) = x^64 + x^4 + x^3 + x + 1.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Gf64(pub u64);

impl Gf64 {
    /// The additive identity (zero).
    pub const ZERO: Self = Gf64(0);
    /// The multiplicative identity (one).
    pub const ONE: Self = Gf64(1);
}

impl BitXor for Gf64 {
    type Output = Self;
    #[inline]
    fn bitxor(self, rhs: Self) -> Self {
        Gf64(self.0 ^ rhs.0)
    }
}

impl ExtField for Gf64 {
    const ZERO: Self = Gf64::ZERO;
    const ONE: Self = Gf64::ONE;

    #[inline]
    fn fmul(self, other: Self) -> Self {
        #[cfg(feature = "profile-count")]
        GFMUL_COUNT.fetch_add(1, Ordering::Relaxed);
        #[cfg(target_arch = "wasm32")]
        {
            let (lo, hi) = clmul_u64(self.0, other.0);
            Gf64(reduce(lo, hi))
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let product = clmul_u64(self.0, other.0);
            Gf64(reduce(product))
        }
    }

    #[inline(always)]
    fn fmul2(a1: Self, b1: Self, a2: Self, b2: Self) -> (Self, Self) {
        Gf64::fmul2(a1, b1, a2, b2)
    }

    fn inv(self) -> Self {
        assert!(self != <Self as ExtField>::ZERO, "cannot invert ZERO");
        // Fermat in GF(2⁶⁴): x⁻¹ = x^(2⁶⁴ − 2) = x² · x⁴ · … · x^(2⁶³).
        let mut y = self.fmul(self); // x²
        let mut result = y;
        for _ in 2..64 {
            y = y.fmul(y);
            result = result.fmul(y);
        }
        result
    }

    fn from_u64(n: u64) -> Self {
        Gf64(n)
    }
}

impl SubfieldOf<Gf64> for bool {
    #[inline]
    fn embed(self) -> Gf64 {
        if self { Gf64::ONE } else { Gf64::ZERO }
    }

    #[inline]
    fn scalar_mul(self, e: Gf64) -> Gf64 {
        // Branchless: mask is all-1s if self, all-0s otherwise.
        // Avoids the full pclmulqdq + reduce and the optional profile-count
        // atomic, at the cost of two ALU ops.
        let mask = (self as u64).wrapping_neg();
        Gf64(e.0 & mask)
    }

    #[inline]
    fn is_zero(self) -> bool {
        !self
    }
}

/// Trivial self-embedding.
impl SubfieldOf<Gf64> for Gf64 {
    #[inline]
    fn embed(self) -> Gf64 {
        self
    }
}

impl Gf64 {
    /// Two independent GF(2^64) multiplications in one call.
    ///
    /// On x86_64 with VPCLMULQDQ + AVX2 this compiles to a single
    /// `vpclmulqdq` on a 256-bit YMM register — two carry-less multiplies
    /// in parallel, with the reduce step also done in 256-bit SIMD. No
    /// pextrq round-trip for intermediate values.
    ///
    /// Fallback: two sequential `gfmul` calls.
    #[inline(always)]
    pub fn fmul2(a1: Self, b1: Self, a2: Self, b2: Self) -> (Self, Self) {
        #[cfg(feature = "profile-count")]
        GFMUL_COUNT.fetch_add(2, Ordering::Relaxed);

        #[cfg(target_arch = "x86_64")]
        {
            gfmul2_vpclmulqdq(a1.0, b1.0, a2.0, b2.0)
        }
        #[cfg(target_arch = "wasm32")]
        {
            gfmul2_wasm_simd(a1.0, b1.0, a2.0, b2.0)
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "wasm32")))]
        {
            (a1.fmul_inner(b1), a2.fmul_inner(b2))
        }
    }

    /// Inner gfmul without profile-count increment (used by gfmul2 fallback).
    #[cfg(not(target_arch = "x86_64"))]
    #[inline(always)]
    fn fmul_inner(self, other: Self) -> Self {
        #[cfg(target_arch = "wasm32")]
        {
            let (lo, hi) = clmul_u64(self.0, other.0);
            Gf64(reduce(lo, hi))
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let product = clmul_u64(self.0, other.0);
            Gf64(reduce(product))
        }
    }
}

/// Two paired GF(2^64) multiplications using VPCLMULQDQ + AVX2.
///
/// One `vpclmulqdq` on a YMM register produces two 128-bit unreduced
/// products. Both are reduced in parallel using 256-bit integer ops,
/// avoiding the pextrq SSE→GPR round-trip entirely.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn gfmul2_vpclmulqdq(a1: u64, b1: u64, a2: u64, b2: u64) -> (Gf64, Gf64) {
    use std::arch::x86_64::*;
    unsafe {
        // Pack: lane 0 = [a1, 0], lane 1 = [a2, 0]
        let a = _mm256_set_epi64x(0, a2 as i64, 0, a1 as i64);
        let b = _mm256_set_epi64x(0, b2 as i64, 0, b1 as i64);

        // Two carry-less multiplies in one instruction.
        let prod = _mm256_clmulepi64_epi128::<0x00>(a, b);

        // Extract lo and hi of each 128-bit lane for reduction.
        // Lane 0: bits [0..127], lane 1: bits [128..255].
        // lo = even 64-bit elements (indices 0, 2), hi = odd (indices 1, 3).
        //
        // Shuffle to separate lo and hi into two YMM registers:
        //   lo_vec = [prod[0], prod[2], ?, ?]  (the low 64 bits of each lane)
        //   hi_vec = [prod[1], prod[3], ?, ?]  (the high 64 bits of each lane)
        //
        // Use _mm256_srli_si256 to shift each 128-bit lane right by 8 bytes
        // to get hi into the low position.
        let hi = _mm256_srli_si256(prod, 8); // [prod[1], 0, prod[3], 0]

        // Reduce both lanes in parallel:
        // p(x) = x^64 + x^4 + x^3 + x + 1
        // Round 1: lo ^= hi ^ (hi << 1) ^ (hi << 3) ^ (hi << 4)
        let h1 = _mm256_slli_epi64(hi, 1);
        let h3 = _mm256_slli_epi64(hi, 3);
        let h4 = _mm256_slli_epi64(hi, 4);
        let folded = _mm256_xor_si256(
            _mm256_xor_si256(prod, hi),
            _mm256_xor_si256(
                _mm256_xor_si256(h1, h3),
                h4,
            ),
        );

        // Round 2: overflow from hi<<1/3/4 lands in bits 64..67.
        // hi2 = (hi >> 63) ^ (hi >> 61) ^ (hi >> 60)
        let hi2 = _mm256_xor_si256(
            _mm256_srli_epi64(hi, 63),
            _mm256_xor_si256(
                _mm256_srli_epi64(hi, 61),
                _mm256_srli_epi64(hi, 60),
            ),
        );
        let h2_1 = _mm256_slli_epi64(hi2, 1);
        let h2_3 = _mm256_slli_epi64(hi2, 3);
        let h2_4 = _mm256_slli_epi64(hi2, 4);
        let result = _mm256_xor_si256(
            _mm256_xor_si256(folded, hi2),
            _mm256_xor_si256(
                _mm256_xor_si256(h2_1, h2_3),
                h2_4,
            ),
        );

        // Extract the two 64-bit results (low element of each 128-bit lane).
        let r1 = _mm256_extract_epi64(result, 0) as u64;
        let r2 = _mm256_extract_epi64(result, 2) as u64;
        (Gf64(r1), Gf64(r2))
    }
}

/// Two paired GF(2^64) multiplications using WASM SIMD128.
///
/// Both clmul loops run in lock-step: lane 0 processes (a1, b1), lane 1
/// processes (a2, b2). `i64x2_shl` / `u64x2_shr` shift both lanes by
/// the same amount, which is exactly what the clmul loop needs. Bit-tests
/// are branchless via per-lane masks.
///
/// The reduce step also runs in parallel across lanes using the same
/// shift-XOR pattern as the scalar version.
#[cfg(target_arch = "wasm32")]
#[inline(always)]
fn gfmul2_wasm_simd(a1: u64, b1: u64, a2: u64, b2: u64) -> (Gf64, Gf64) {
    use core::arch::wasm32::*;

    let v_a = i64x2(a1 as i64, a2 as i64);
    let mut v_r_lo = i64x2(0, 0);
    let mut v_r_hi = i64x2(0, 0);

    // Branchless clmul: 64 iterations, one bit per iteration.
    // Per-lane mask selects whether to XOR the shifted `a` contribution.
    for i in 0..64u32 {
        let m1 = ((b1 >> i) & 1).wrapping_neg() as i64; // 0 or -1
        let m2 = ((b2 >> i) & 1).wrapping_neg() as i64;
        let mask = i64x2(m1, m2);

        // r_lo ^= (a << i) & mask
        let shifted_lo = i64x2_shl(v_a, i);
        v_r_lo = v128_xor(v_r_lo, v128_and(shifted_lo, mask));

        // r_hi ^= (a >> (64-i)) & mask   (skip when i==0: shift by 64 is UB)
        if i != 0 {
            let shifted_hi = u64x2_shr(v_a, 64 - i);
            v_r_hi = v128_xor(v_r_hi, v128_and(shifted_hi, mask));
        }
    }

    // Reduce both lanes in parallel.
    // p(x) = x^64 + x^4 + x^3 + x + 1
    // Round 1: lo ^= hi ^ (hi<<1) ^ (hi<<3) ^ (hi<<4)
    let h1 = i64x2_shl(v_r_hi, 1);
    let h3 = i64x2_shl(v_r_hi, 3);
    let h4 = i64x2_shl(v_r_hi, 4);
    let folded = v128_xor(
        v128_xor(v_r_lo, v_r_hi),
        v128_xor(v128_xor(h1, h3), h4),
    );

    // Round 2: overflow bits from hi<<1/3/4
    let hi2 = v128_xor(
        u64x2_shr(v_r_hi, 63),
        v128_xor(
            u64x2_shr(v_r_hi, 61),
            u64x2_shr(v_r_hi, 60),
        ),
    );
    let h2_1 = i64x2_shl(hi2, 1);
    let h2_3 = i64x2_shl(hi2, 3);
    let h2_4 = i64x2_shl(hi2, 4);
    let result = v128_xor(
        v128_xor(folded, hi2),
        v128_xor(v128_xor(h2_1, h2_3), h2_4),
    );

    let r1 = i64x2_extract_lane::<0>(result) as u64;
    let r2 = i64x2_extract_lane::<1>(result) as u64;
    (Gf64(r1), Gf64(r2))
}

/// Carry-less (polynomial) multiplication of two u64 values.
///
/// Returns the full 128-bit product without reduction.
///
/// On x86_64 this compiles to a single PCLMULQDQ instruction (requires
/// `target-feature=+pclmulqdq` via `.cargo/config.toml`). On other
/// architectures it falls back to a portable implementation.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn clmul_u64(a: u64, b: u64) -> u128 {
    use std::arch::x86_64::*;

    unsafe {
        let a_vec = _mm_set_epi64x(0, a as i64);
        let b_vec = _mm_set_epi64x(0, b as i64);
        let result = _mm_clmulepi64_si128(a_vec, b_vec, 0x00);

        let lo = _mm_extract_epi64(result, 0) as u64;
        let hi = _mm_extract_epi64(result, 1) as u64;
        (hi as u128) << 64 | lo as u128
    }
}

/// wasm32-specialised carry-less multiply using explicit (lo, hi) u64 pairs.
///
/// The portable fallback uses Rust `u128` shifts, which LLVM lowers to
/// `call $__ashlti3` (a compiler-rt helper) on wasm32 — one function call
/// per set bit of `b` (~32 on average). By keeping everything as plain
/// `u64` ops we get inline `i64.shl` / `i64.shr_u` / `i64.xor` instead.
#[cfg(target_arch = "wasm32")]
#[inline(always)]
fn clmul_u64(a: u64, b: u64) -> (u64, u64) {
    let mut r_lo: u64 = 0;
    let mut r_hi: u64 = 0;
    for i in 0..64u32 {
        if (b >> i) & 1 == 1 {
            if i == 0 {
                r_lo ^= a;
            } else {
                r_lo ^= a << i;
                r_hi ^= a >> (64 - i);
            }
        }
    }
    (r_lo, r_hi)
}

/// Portable carry-less multiply fallback for non-x86_64, non-wasm32 targets.
#[cfg(not(any(target_arch = "x86_64", target_arch = "wasm32")))]
#[inline]
fn clmul_u64(a: u64, b: u64) -> u128 {
    let mut result: u128 = 0;
    let a = a as u128;
    for i in 0..64 {
        if (b >> i) & 1 == 1 {
            result ^= a << i;
        }
    }
    result
}

/// Reduce a 128-bit polynomial product modulo p(x) = x^64 + x^4 + x^3 + x + 1.
///
/// Two rounds of reduction suffice: the first reduces bits 64..127 into
/// at most 68 bits; the second reduces the remaining bits 64..67.
///
/// On wasm32, uses explicit (lo, hi) u64 pairs to avoid u128 shifts that
/// lower to compiler-rt helper calls.
#[cfg(target_arch = "wasm32")]
#[inline(always)]
fn reduce(lo: u64, hi: u64) -> u64 {
    // Round 1: fold bits 64..127
    let lo = lo ^ hi ^ (hi << 1) ^ (hi << 3) ^ (hi << 4);
    // Overflow from the hi<<1/3/4 shifts lands in bits 64..67.
    let hi2 = (hi >> 63) ^ (hi >> 61) ^ (hi >> 60);
    // Round 2: fold those remaining ≤4 bits
    lo ^ hi2 ^ (hi2 << 1) ^ (hi2 << 3) ^ (hi2 << 4)
}

/// Reduce a 128-bit polynomial product modulo p(x) = x^64 + x^4 + x^3 + x + 1.
///
/// Two rounds of reduction suffice: the first reduces bits 64..127 into
/// at most 68 bits; the second reduces the remaining bits 64..67.
#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn reduce(val: u128) -> u64 {
    let (mut val_lo, val_hi) = (val as u64, (val >> 64) as u64);
    // Round 1: fold bits 64..127
    val_lo ^= val_hi ^ (val_hi << 1) ^ (val_hi << 3) ^ (val_hi << 4);
    let hi2 = (val_hi >> 63) ^ (val_hi >> 61) ^ (val_hi >> 60);
    // Round 2: fold bits 64..67
    val_lo ^ hi2 ^ (hi2 << 1) ^ (hi2 << 3) ^ (hi2 << 4)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_basic_arithmetic() {
        let zero = Gf64::ZERO;
        let one = Gf64::ONE;

        assert_eq!(one.fmul(one), one);
        assert_eq!(one.fmul(zero), zero);
        assert_eq!(zero.fmul(one), zero);
        assert_eq!(one ^ one, zero);
        assert_eq!(one ^ zero, one);
    }

    #[test]
    fn test_associativity() {
        let a = Gf64(0x123456789ABCDEF0);
        let b = Gf64(0xFEDCBA9876543210);
        let c = Gf64(0xDEADBEEFCAFEBABE);

        let ab_c = a.fmul(b).fmul(c);
        let a_bc = a.fmul(b.fmul(c));
        assert_eq!(ab_c, a_bc);
    }

    #[test]
    fn test_commutativity() {
        let a = Gf64(0xAAAABBBBCCCCDDDD);
        let b = Gf64(0x1111222233334444);

        assert_eq!(a.fmul(b), b.fmul(a));
    }

    #[test]
    fn test_distributivity() {
        let a = Gf64(0x123456789ABCDEF0);
        let b = Gf64(0xFEDCBA9876543210);
        let c = Gf64(0xDEADBEEFCAFEBABE);

        // a * (b + c) = a*b + a*c
        let lhs = a.fmul(b ^ c);
        let rhs = a.fmul(b) ^ a.fmul(c);
        assert_eq!(lhs, rhs);
    }

    #[test]
    fn test_subfield_embed() {
        assert_eq!(<bool as SubfieldOf<Gf64>>::embed(false), Gf64::ZERO);
        assert_eq!(<bool as SubfieldOf<Gf64>>::embed(true), Gf64::ONE);
    }

    #[test]
    fn test_inv_round_trip() {
        // For a handful of nonzero elements, x · inv(x) = 1.
        for raw in [1u64, 2, 3, 0x1234_5678, 0xDEAD_BEEF_CAFE_BABE, 0xFFFF_FFFF_FFFF_FFFF] {
            let x = Gf64(raw);
            let xi = x.inv();
            assert_eq!(x.fmul(xi), Gf64::ONE, "x={raw:#x}");
        }
    }

    #[test]
    fn test_gfmul2_matches_sequential() {
        let pairs: Vec<(u64, u64)> = vec![
            (0x1234_5678, 0xABCD_EF01),
            (0xDEAD_BEEF, 0xCAFE_BABE),
            (1, u64::MAX),
            (0, 42),
        ];
        for i in (0..pairs.len()).step_by(2) {
            let (a1, b1) = pairs[i];
            let (a2, b2) = pairs[i + 1];
            let (r1, r2) = Gf64::fmul2(Gf64(a1), Gf64(b1), Gf64(a2), Gf64(b2));
            assert_eq!(r1, Gf64(a1).fmul(Gf64(b1)), "pair {i} mismatch");
            assert_eq!(r2, Gf64(a2).fmul(Gf64(b2)), "pair {i}+1 mismatch");
        }
    }

    #[test]
    fn test_from_u64_distinct() {
        // from_u64 must produce distinct field elements for distinct inputs.
        let values: Vec<_> = (0..10u64).map(Gf64::from_u64).collect();
        for i in 0..values.len() {
            for j in (i + 1)..values.len() {
                assert_ne!(values[i], values[j], "from_u64({i}) == from_u64({j})");
            }
        }
        assert_eq!(Gf64::from_u64(0), <Gf64 as ExtField>::ZERO);
        assert_eq!(Gf64::from_u64(1), <Gf64 as ExtField>::ONE);
    }
}
