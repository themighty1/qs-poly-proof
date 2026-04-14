//! Core logic for the QuickSilver polynomial proof protocol.
//!
//! This crate implements the polynomial satisfiability proof from QuickSilver
//! (Yang et al., CCS'21), Section 3.2 / Figure 6. It is a pure-logic crate
//! with no IO or async — messages are returned as plain structs.
//!
//! # Setting
//!
//! The protocol is generic over two type parameters:
//!
//! - **`E: ExtField`** — the extension field used for MACs, keys, and Delta
//!   (e.g., GF(2^128) via [`Block`]).
//! - **`W: SubfieldOf<E>`** — the witness value type, a subfield element that
//!   embeds into `E` (e.g., `bool` for F_2, or `u64` for F_{2^64}).
//!
//! # Usage
//!
//! 1. Define constraint circuits using [`circuit::CircuitBuilder`].
//! 2. Construct a [`Prover`](prover::Prover) / [`Verifier`](verifier::Verifier)
//!    with the list of circuits. The max degree is determined automatically.
//! 3. Call `accumulate` for each constraint row (a circuit ID + witness).
//! 4. Call `finalize` to produce / check the proof.

pub mod circuit;
pub mod fixtures;
pub mod gf64;
pub mod prover;
pub mod verifier;

use std::fmt::Debug;
use std::ops::BitXor;

use mpz_core::Block;
use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Traits
// ---------------------------------------------------------------------------

/// An extension field element used for MACs, keys, and Delta.
///
/// In characteristic-2 binary fields, addition is XOR.
pub trait ExtField:
    Copy
    + Clone
    + Debug
    + PartialEq
    + BitXor<Output = Self>
    + Send
    + Sync
    + 'static
{
    /// The additive identity.
    const ZERO: Self;
    /// The multiplicative identity.
    const ONE: Self;
    /// Field multiplication.
    fn fmul(self, other: Self) -> Self;

    /// Two independent field multiplications in one call. On hardware with
    /// VPCLMULQDQ this compiles to a single 256-bit instruction. The
    /// default falls back to two sequential `fmul` calls.
    #[inline]
    fn fmul2(a1: Self, b1: Self, a2: Self, b2: Self) -> (Self, Self) {
        (a1.fmul(b1), a2.fmul(b2))
    }

    /// Multiplicative inverse.
    ///
    /// Implementations should panic or return an unspecified value on `ZERO`
    /// (which has no inverse). For binary fields GF(2ⁿ), a correct default
    /// implementation is Fermat: `self^(2ⁿ − 2)` via repeated squaring.
    fn inv(self) -> Self;

    /// Lift a non-negative integer into the field.
    ///
    /// For binary fields GF(2ⁿ), this interprets `n` as the bit-pattern of a
    /// polynomial basis element: `from_u64(0) = ZERO`, `from_u64(1) = ONE`,
    /// `from_u64(2) = X`, etc. Distinct `n` values yield distinct field
    /// elements (as long as they fit in the field's bit width).
    fn from_u64(n: u64) -> Self;
}

/// A subfield element that can be embedded into extension field `E`.
///
/// # Mathematical invariants
///
/// Implementors **must** ensure:
///
/// 1. **Subfield relationship**: the type genuinely represents a subfield of
///    `E`. For binary fields F_{2^a} ⊂ F_{2^b}, this requires that `a`
///    divides `b` exactly.
///
/// 2. **Field homomorphism**: `embed` must preserve addition and
///    multiplication:
///    - `embed(x + y) = embed(x) ^ embed(y)`
///    - `embed(x * y) = embed(x).fmul(embed(y))`
///    - `embed(0) = E::ZERO`
///    - `embed(1) = E::ONE`
///
/// Violating these invariants produces an unsound protocol.
pub trait SubfieldOf<E: ExtField>:
    Copy + Clone + Debug + PartialEq + Send + Sync + 'static
{
    /// Embed this subfield element into the extension field.
    fn embed(self) -> E;

    /// Compute `self · e` in the extension field.
    ///
    /// Default implementation: `self.embed().fmul(e)`. Subfield types with
    /// a cheaper representation (e.g. `bool` in characteristic 2, where the
    /// product is a branchless mask-AND) should override to skip the full
    /// field multiplication.
    #[inline]
    fn scalar_mul(self, e: E) -> E {
        self.embed().fmul(e)
    }

    /// True if this element is the additive identity of the subfield.
    ///
    /// Default: `self.embed() == E::ZERO`. For bool witnesses this is true
    /// ~50% of the time on random input; for dense subfields like GF(2ⁿ)
    /// self-embeddings it's almost never true.
    #[inline]
    fn is_zero(self) -> bool {
        self.embed() == E::ZERO
    }
}

// ---------------------------------------------------------------------------
// Trait implementations for Block (GF(2^128))
// ---------------------------------------------------------------------------

impl ExtField for Block {
    const ZERO: Self = Block::ZERO;
    const ONE: Self = Block::ONE;

    #[inline]
    fn fmul(self, other: Self) -> Self {
        Block::gfmul(self, other)
    }

    fn inv(self) -> Self {
        assert!(self != <Self as ExtField>::ZERO, "cannot invert ZERO");
        let mut y = self.fmul(self);
        let mut result = y;
        for _ in 2..128 {
            y = y.fmul(y);
            result = result.fmul(y);
        }
        result
    }

    fn from_u64(n: u64) -> Self {
        let mut bytes = [0u8; 16];
        bytes[..8].copy_from_slice(&n.to_le_bytes());
        Block::new(bytes)
    }
}

impl SubfieldOf<Block> for bool {
    #[inline]
    fn embed(self) -> Block {
        if self { Block::ONE } else { Block::ZERO }
    }

    #[inline]
    fn scalar_mul(self, e: Block) -> Block {
        if self { e } else { <Block as ExtField>::ZERO }
    }

    #[inline]
    fn is_zero(self) -> bool {
        !self
    }
}

impl SubfieldOf<Block> for Block {
    #[inline]
    fn embed(self) -> Block {
        self
    }
}

// ---------------------------------------------------------------------------
// Protocol types
// ---------------------------------------------------------------------------

/// Prover's view of a single authenticated witness value.
///
/// The verifier holds the corresponding key `k = mac ^ (value.embed() * delta)`.
#[derive(Debug, Clone, Copy)]
pub struct AuthValue<E: ExtField, W: SubfieldOf<E>> {
    /// The witness value in the subfield.
    pub value: W,
    /// The MAC in the extension field.
    pub mac: E,
}

/// Verifier's view of a single authenticated witness value.
///
/// `key = mac ^ (value.embed() * delta)`.
#[derive(Debug, Clone, Copy)]
pub struct VerifierKey<E: ExtField> {
    /// The key in the extension field.
    pub key: E,
}

/// The proof message sent from prover to verifier.
///
/// Contains d_max coefficients in the extension field.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProofMessage<E> {
    /// Coefficients U_0, ..., U_{d-1}.
    pub coefficients: Vec<E>,
}

/// Prover's side of a VOPE correlation.
///
/// Masking values A*_0, ..., A*_{d-1} such that
/// `sum(A*_h * Delta^h) = B*` (the verifier's side).
#[derive(Debug, Clone)]
pub struct ProverVope<E> {
    /// Masking coefficients A*_0, ..., A*_{d-1}.
    pub coeffs: Vec<E>,
}

/// Verifier's side of the VOPE correlation.
///
/// `B* = sum(A*_h * Delta^h)`.
#[derive(Debug, Clone)]
pub struct VerifierVope<E> {
    /// The check value B*.
    pub check: E,
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit::CircuitBuilder;
    use mpz_core::Block;
    use rand::{Rng, SeedableRng, rngs::StdRng};

    fn random_block(rng: &mut impl Rng) -> Block {
        let mut bytes = [0u8; 16];
        rng.fill(&mut bytes);
        Block::new(bytes)
    }

    fn authenticate<W: SubfieldOf<Block>>(
        value: W,
        delta: Block,
        rng: &mut impl Rng,
    ) -> (AuthValue<Block, W>, VerifierKey<Block>) {
        let mac = random_block(rng);
        let key = mac ^ value.embed().fmul(delta);
        (AuthValue { value, mac }, VerifierKey { key })
    }

    fn auth_all<W: SubfieldOf<Block>>(
        values: &[W],
        delta: Block,
        rng: &mut impl Rng,
    ) -> (Vec<AuthValue<Block, W>>, Vec<VerifierKey<Block>>) {
        let mut pw = Vec::new();
        let mut vk = Vec::new();
        for &v in values {
            let (a, k) = authenticate(v, delta, rng);
            pw.push(a);
            vk.push(k);
        }
        (pw, vk)
    }

    fn mock_vope(
        d: usize,
        delta: Block,
        rng: &mut impl Rng,
    ) -> (ProverVope<Block>, VerifierVope<Block>) {
        let coeffs: Vec<Block> = (0..d).map(|_| random_block(rng)).collect();
        let mut check = Block::ZERO;
        let mut delta_power = Block::ONE;
        for &c in &coeffs {
            check = check ^ c.fmul(delta_power);
            delta_power = delta_power.fmul(delta);
        }
        (ProverVope { coeffs }, VerifierVope { check })
    }

    /// Build the AND gate circuit: w0·w1 + w2 = 0.
    fn and_gate_circuit() -> crate::circuit::Circuit<Block> {
        let mut cb = CircuitBuilder::new();
        let w0 = cb.var(0);
        let w1 = cb.var(1);
        let w2 = cb.var(2);
        let prod = cb.mul(w0, w1);
        let out = cb.add(prod, w2);
        cb.build(out)
    }

    #[test]
    fn test_block_inv_round_trip() {
        let mut rng = StdRng::seed_from_u64(123);
        for _ in 0..10 {
            let x = random_block(&mut rng);
            if x == <Block as ExtField>::ZERO {
                continue;
            }
            let xi = x.inv();
            assert_eq!(x.fmul(xi), <Block as ExtField>::ONE);
        }
    }

    #[test]
    fn test_block_from_u64_distinct() {
        let values: Vec<_> = (0..20u64).map(<Block as ExtField>::from_u64).collect();
        for i in 0..values.len() {
            for j in (i + 1)..values.len() {
                assert_ne!(values[i], values[j]);
            }
        }
    }

    /// Honest AND gate: w0=1, w1=1, w2=1 → 1·1+1=0 in F_2.
    #[test]
    fn test_and_gate_bool() {
        let mut rng = StdRng::seed_from_u64(42);
        let delta = random_block(&mut rng);
        let chi = random_block(&mut rng);

        let circuit = and_gate_circuit();
        let values: Vec<bool> = vec![true, true, true];
        let (pw, vk) = auth_all(&values, delta, &mut rng);

        let d_max = circuit.degree();
        let (pv, vv) = mock_vope(d_max, delta, &mut rng);

        let mut p = prover::Prover::new(vec![circuit.clone()]);
        p.accumulate(&[(0, pw.as_slice())], chi);
        let proof = p.finalize(&pv);

        let mut v = verifier::Verifier::new(delta, vec![circuit]);
        v.accumulate(&[(0, vk.as_slice())], chi);
        assert!(v.finalize(&proof, &vv).is_ok(), "honest AND gate must verify");
    }

    /// Dishonest AND gate: w0=1, w1=1, w2=0 → 1·1+0=1≠0.
    #[test]
    fn test_and_gate_dishonest() {
        let mut rng = StdRng::seed_from_u64(99);
        let delta = random_block(&mut rng);
        let chi = random_block(&mut rng);

        let circuit = and_gate_circuit();
        let values: Vec<bool> = vec![true, true, false];
        let (pw, vk) = auth_all(&values, delta, &mut rng);

        let d_max = circuit.degree();
        let (pv, vv) = mock_vope(d_max, delta, &mut rng);

        let mut p = prover::Prover::new(vec![circuit.clone()]);
        p.accumulate(&[(0, pw.as_slice())], chi);
        let proof = p.finalize(&pv);

        let mut v = verifier::Verifier::new(delta, vec![circuit]);
        v.accumulate(&[(0, vk.as_slice())], chi);
        assert!(v.finalize(&proof, &vv).is_err(), "dishonest must be rejected");
    }

    /// Multiple evaluations batched with one chi.
    #[test]
    fn test_multiple_evaluations_batched() {
        let mut rng = StdRng::seed_from_u64(555);
        let delta = random_block(&mut rng);
        let chi = random_block(&mut rng);

        let circuit = and_gate_circuit();
        let vals1: Vec<bool> = vec![true, true, true];
        let vals2: Vec<bool> = vec![false, true, false];
        let (pw1, vk1) = auth_all(&vals1, delta, &mut rng);
        let (pw2, vk2) = auth_all(&vals2, delta, &mut rng);

        let d_max = circuit.degree();
        let (pv, vv) = mock_vope(d_max, delta, &mut rng);

        let mut p = prover::Prover::new(vec![circuit.clone()]);
        p.accumulate(&[(0, pw1.as_slice()), (0, pw2.as_slice())], chi);
        let proof = p.finalize(&pv);

        let mut v = verifier::Verifier::new(delta, vec![circuit]);
        v.accumulate(&[(0, vk1.as_slice()), (0, vk2.as_slice())], chi);
        assert!(v.finalize(&proof, &vv).is_ok(), "batched must verify");
    }

    /// Streaming: two separate accumulate calls with different chi values.
    #[test]
    fn test_streaming_batches() {
        let mut rng = StdRng::seed_from_u64(777);
        let delta = random_block(&mut rng);
        let chi_1 = random_block(&mut rng);
        let chi_2 = random_block(&mut rng);

        let circuit = and_gate_circuit();
        let vals1: Vec<bool> = vec![true, true, true];
        let vals2: Vec<bool> = vec![false, false, false];
        let (pw1, vk1) = auth_all(&vals1, delta, &mut rng);
        let (pw2, vk2) = auth_all(&vals2, delta, &mut rng);

        let d_max = circuit.degree();
        let (pv, vv) = mock_vope(d_max, delta, &mut rng);

        let mut p = prover::Prover::new(vec![circuit.clone()]);
        p.accumulate(&[(0, pw1.as_slice())], chi_1);
        p.accumulate(&[(0, pw2.as_slice())], chi_2);
        let proof = p.finalize(&pv);

        let mut v = verifier::Verifier::new(delta, vec![circuit]);
        v.accumulate(&[(0, vk1.as_slice())], chi_1);
        v.accumulate(&[(0, vk2.as_slice())], chi_2);
        assert!(v.finalize(&proof, &vv).is_ok(), "streaming must verify");
    }

    /// Block (extension field) witnesses.
    #[test]
    fn test_block_witness() {
        let mut rng = StdRng::seed_from_u64(200);
        let delta = random_block(&mut rng);
        let chi = random_block(&mut rng);

        let circuit = and_gate_circuit();
        let a = random_block(&mut rng);
        let b = random_block(&mut rng);
        let c = a.fmul(b); // a·b + c = 0 in char 2

        let (pw, vk) = auth_all(&[a, b, c], delta, &mut rng);

        let d_max = circuit.degree();
        let (pv, vv) = mock_vope(d_max, delta, &mut rng);

        let mut p = prover::Prover::new(vec![circuit.clone()]);
        p.accumulate(&[(0, pw.as_slice())], chi);
        let proof = p.finalize(&pv);

        let mut v = verifier::Verifier::new(delta, vec![circuit]);
        v.accumulate(&[(0, vk.as_slice())], chi);
        assert!(v.finalize(&proof, &vv).is_ok(), "Block witness must verify");
    }

    /// Mixed degrees: one degree-2 and one degree-1 circuit.
    #[test]
    fn test_mixed_degrees() {
        let mut rng = StdRng::seed_from_u64(333);
        let delta = random_block(&mut rng);
        let chi = random_block(&mut rng);

        // Circuit 0 (degree 2): w0·w1 + w2 = 0
        let circ0 = and_gate_circuit();
        // Circuit 1 (degree 1): w0 + w1 = 0
        let mut cb = CircuitBuilder::new();
        let a = cb.var(0);
        let b = cb.var(1);
        let out = cb.add(a, b);
        let circ1 = cb.build(out);

        let vals0: Vec<bool> = vec![true, true, true];
        let vals1: Vec<bool> = vec![false, false];
        let (pw0, vk0) = auth_all(&vals0, delta, &mut rng);
        let (pw1, vk1) = auth_all(&vals1, delta, &mut rng);

        let circuits = vec![circ0, circ1];
        let d_max = circuits.iter().map(|c| c.degree()).max().unwrap();
        let (pv, vv) = mock_vope(d_max, delta, &mut rng);

        let mut p = prover::Prover::new(circuits.clone());
        p.accumulate(&[(0, pw0.as_slice()), (1, pw1.as_slice())], chi);
        let proof = p.finalize(&pv);

        let mut v = verifier::Verifier::new(delta, circuits);
        v.accumulate(&[(0, vk0.as_slice()), (1, vk1.as_slice())], chi);
        assert!(v.finalize(&proof, &vv).is_ok(), "mixed degrees must verify");
    }
}
