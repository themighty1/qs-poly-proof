//! Verifier-side logic for the QuickSilver polynomial proof.

use crate::{
    ExtField, ProofMessage, VerifierKey, VerifierVope,
    circuit::{Circuit, CircuitNode},
};

/// Errors from proof verification.
#[derive(Debug, thiserror::Error)]
pub enum VerifyError {
    /// The proof check equation did not hold.
    #[error("proof verification failed: check equation does not hold")]
    Invalid,
}

/// Stateful verifier for the QuickSilver polynomial proof.
///
/// Constructed with the same constraint circuits as the prover.
/// Accumulates the same evaluations in the same order, then checks
/// the proof.
pub struct Verifier<E: ExtField> {
    circuits: Vec<Circuit<E>>,
    d_max: usize,
    delta_pow: Vec<E>,
    accumulator: E,
}

impl<E: ExtField> Verifier<E> {
    /// Create a new verifier with the global MAC key and constraint circuits.
    pub fn new(delta: E, circuits: Vec<Circuit<E>>) -> Self {
        let d_max = circuits.iter().map(|c| c.degree()).max().unwrap_or(0);
        let mut delta_pow = vec![E::ONE; d_max + 1];
        for i in 1..=d_max {
            delta_pow[i] = delta_pow[i - 1].fmul(delta);
        }
        Self {
            circuits,
            d_max,
            delta_pow,
            accumulator: E::ZERO,
        }
    }

    /// The max degree across all polynomials.
    pub fn degree(&self) -> usize {
        self.d_max
    }

    /// Accumulate a batch of polynomial evaluations with a batching
    /// challenge `chi`.
    pub fn accumulate(
        &mut self,
        evaluations: &[(usize, &[VerifierKey<E>])],
        chi: E,
    ) {
        let mut chi_power = E::ONE;
        for &(poly_id, keys) in evaluations {
            let b = self.evaluate_circuit(poly_id, keys);
            self.accumulator = self.accumulator ^ b.fmul(chi_power);
            chi_power = chi_power.fmul(chi);
        }
    }

    /// Reset the accumulator to zero for reuse.
    pub fn reset(&mut self) {
        self.accumulator = E::ZERO;
    }

    /// Check the proof against the accumulated evaluations.
    pub fn finalize(
        self,
        proof: &ProofMessage<E>,
        vope: &VerifierVope<E>,
    ) -> Result<(), VerifyError> {
        assert_eq!(proof.coefficients.len(), self.d_max);

        let w = self.accumulator ^ vope.check;

        let mut rhs = E::ZERO;
        for h in 0..self.d_max {
            rhs = rhs ^ proof.coefficients[h].fmul(self.delta_pow[h]);
        }

        if w != rhs {
            return Err(VerifyError::Invalid);
        }

        Ok(())
    }

    /// Walk the circuit bottom-up, computing a single scalar per node
    /// (substituting verifier keys for variables, with Δ-power alignment
    /// for Add nodes of different degrees).
    fn evaluate_circuit(&self, poly_id: usize, keys: &[VerifierKey<E>]) -> E {
        let circuit = &self.circuits[poly_id];
        let mut node_vals: Vec<E> = Vec::with_capacity(circuit.nodes.len());

        for node in &circuit.nodes {
            let val = match *node {
                CircuitNode::Var(idx) => keys[idx].key,
                CircuitNode::Const(c) => c,
                CircuitNode::Mul(a, b) => node_vals[a].fmul(node_vals[b]),
                CircuitNode::Add(a, b) => {
                    let da = circuit.node_degrees[a];
                    let db = circuit.node_degrees[b];
                    let d = da.max(db);
                    let shift_a = d - da;
                    let shift_b = d - db;
                    let va = if shift_a == 0 {
                        node_vals[a]
                    } else {
                        node_vals[a].fmul(self.delta_pow[shift_a])
                    };
                    let vb = if shift_b == 0 {
                        node_vals[b]
                    } else {
                        node_vals[b].fmul(self.delta_pow[shift_b])
                    };
                    va ^ vb
                }
            };
            node_vals.push(val);
        }

        let shift = self.d_max - circuit.degree();
        if shift == 0 {
            node_vals[circuit.output]
        } else {
            node_vals[circuit.output].fmul(self.delta_pow[shift])
        }
    }
}
