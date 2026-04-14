//! Prover-side logic for the QuickSilver polynomial proof.

use crate::{
    AuthValue, ExtField, ProofMessage, ProverVope, SubfieldOf,
    circuit::{Circuit, CircuitNode},
};

/// Pre-computed evaluation layout for one circuit.
struct CircuitLayout {
    /// Offset of each node's coefficient vector in the scratch buffer.
    node_offsets: Vec<usize>,
    /// Total scratch slots needed for this circuit.
    scratch_size: usize,
}

impl CircuitLayout {
    fn from_circuit<E: ExtField>(circuit: &Circuit<E>) -> Self {
        let mut node_offsets = vec![0usize; circuit.nodes.len()];
        let mut offset = 0;
        for (i, &deg) in circuit.node_degrees.iter().enumerate() {
            node_offsets[i] = offset;
            offset += deg + 1;
        }
        Self {
            node_offsets,
            scratch_size: offset,
        }
    }
}

/// Stateful prover for the QuickSilver polynomial proof.
///
/// Constructed with a list of constraint circuits. A scratch buffer is
/// pre-allocated at construction — no heap allocations occur during
/// [`accumulate`](Prover::accumulate).
pub struct Prover<E: ExtField> {
    circuits: Vec<Circuit<E>>,
    layouts: Vec<CircuitLayout>,
    scratch: Vec<E>,
    d_max: usize,
    accumulators: Vec<E>,
}

impl<E: ExtField> Prover<E> {
    /// Create a new prover with the given constraint circuits.
    pub fn new(circuits: Vec<Circuit<E>>) -> Self {
        let d_max = circuits.iter().map(|c| c.degree()).max().unwrap_or(0);
        let layouts: Vec<CircuitLayout> = circuits
            .iter()
            .map(CircuitLayout::from_circuit)
            .collect();
        let max_scratch = layouts.iter().map(|l| l.scratch_size).max().unwrap_or(0);

        Self {
            circuits,
            layouts,
            scratch: vec![E::ZERO; max_scratch],
            d_max,
            accumulators: vec![E::ZERO; d_max + 1],
        }
    }

    /// The max degree across all polynomials.
    pub fn degree(&self) -> usize {
        self.d_max
    }

    /// Reset the accumulators to zero, allowing reuse.
    pub fn reset(&mut self) {
        for acc in &mut self.accumulators {
            *acc = E::ZERO;
        }
    }

    /// Accumulate a batch of polynomial evaluations with a batching
    /// challenge `chi`.
    pub fn accumulate<W: SubfieldOf<E>>(
        &mut self,
        evaluations: &[(usize, &[AuthValue<E, W>])],
        chi: E,
    ) {
        let mut chi_power = E::ONE;
        for &(poly_id, inputs) in evaluations {
            self.evaluate_circuit(poly_id, inputs, chi_power);
            chi_power = chi_power.fmul(chi);
        }
    }

    /// Apply VOPE mask and produce the final proof message.
    pub fn finalize(mut self, vope: &ProverVope<E>) -> ProofMessage<E> {
        assert_eq!(vope.coeffs.len(), self.d_max);

        for h in 0..self.d_max {
            self.accumulators[h] = self.accumulators[h] ^ vope.coeffs[h];
        }
        self.accumulators.truncate(self.d_max);

        ProofMessage { coefficients: self.accumulators }
    }

    /// Walk the circuit bottom-up, computing coefficient vectors in x
    /// (standing for Δ) at each node, then accumulate the output with
    /// degree-shift and χ-scaling.
    fn evaluate_circuit<W: SubfieldOf<E>>(
        &mut self,
        poly_id: usize,
        inputs: &[AuthValue<E, W>],
        chi_power: E,
    ) {
        let circuit = &self.circuits[poly_id];
        let layout = &self.layouts[poly_id];
        let scratch = &mut self.scratch;

        for (i, node) in circuit.nodes.iter().enumerate() {
            let offset = layout.node_offsets[i];
            match *node {
                CircuitNode::Var(idx) => {
                    let auth = &inputs[idx];
                    scratch[offset] = auth.mac;
                    scratch[offset + 1] = auth.value.embed();
                }
                CircuitNode::Const(c) => {
                    scratch[offset] = c;
                }
                CircuitNode::Mul(a, b) => {
                    let out_len = circuit.node_degrees[i] + 1;
                    for k in 0..out_len {
                        scratch[offset + k] = E::ZERO;
                    }

                    match (circuit.nodes[a], circuit.nodes[b]) {
                        (CircuitNode::Var(a_idx), CircuitNode::Var(b_idx)) => {
                            let a_auth = &inputs[a_idx];
                            let b_auth = &inputs[b_idx];
                            scratch[offset] =
                                scratch[offset] ^ a_auth.mac.fmul(b_auth.mac);
                            scratch[offset + 1] = scratch[offset + 1]
                                ^ b_auth.value.scalar_mul(a_auth.mac)
                                ^ a_auth.value.scalar_mul(b_auth.mac);
                            scratch[offset + 2] = scratch[offset + 2]
                                ^ a_auth.value.scalar_mul(b_auth.value.embed());
                        }
                        (CircuitNode::Var(a_idx), _) => {
                            let a_auth = &inputs[a_idx];
                            let a_mac = a_auth.mac;
                            let a_w = a_auth.value;
                            let b_off = layout.node_offsets[b];
                            let b_len = circuit.node_degrees[b] + 1;
                            let mut bi = 0;
                            while bi + 1 < b_len {
                                let b0 = scratch[b_off + bi];
                                let b1 = scratch[b_off + bi + 1];
                                let (r0, r1) = E::fmul2(b0, a_mac, b1, a_mac);
                                scratch[offset + bi] = scratch[offset + bi] ^ r0;
                                scratch[offset + bi + 1] =
                                    scratch[offset + bi + 1] ^ a_w.scalar_mul(b0) ^ r1;
                                scratch[offset + bi + 2] =
                                    scratch[offset + bi + 2] ^ a_w.scalar_mul(b1);
                                bi += 2;
                            }
                            if bi < b_len {
                                let b_val = scratch[b_off + bi];
                                scratch[offset + bi] =
                                    scratch[offset + bi] ^ b_val.fmul(a_mac);
                                scratch[offset + bi + 1] =
                                    scratch[offset + bi + 1] ^ a_w.scalar_mul(b_val);
                            }
                        }
                        (_, CircuitNode::Var(b_idx)) => {
                            let a_off = layout.node_offsets[a];
                            let a_len = circuit.node_degrees[a] + 1;
                            let b_auth = &inputs[b_idx];
                            let b_mac = b_auth.mac;
                            let b_w = b_auth.value;
                            let mut ai = 0;
                            while ai + 1 < a_len {
                                let a0 = scratch[a_off + ai];
                                let a1 = scratch[a_off + ai + 1];
                                let (r0, r1) = E::fmul2(a0, b_mac, a1, b_mac);
                                scratch[offset + ai] = scratch[offset + ai] ^ r0;
                                scratch[offset + ai + 1] =
                                    scratch[offset + ai + 1] ^ b_w.scalar_mul(a0) ^ r1;
                                scratch[offset + ai + 2] =
                                    scratch[offset + ai + 2] ^ b_w.scalar_mul(a1);
                                ai += 2;
                            }
                            if ai < a_len {
                                let a_val = scratch[a_off + ai];
                                scratch[offset + ai] =
                                    scratch[offset + ai] ^ a_val.fmul(b_mac);
                                scratch[offset + ai + 1] =
                                    scratch[offset + ai + 1] ^ b_w.scalar_mul(a_val);
                            }
                        }
                        _ => {
                            let a_off = layout.node_offsets[a];
                            let a_len = circuit.node_degrees[a] + 1;
                            let b_off = layout.node_offsets[b];
                            let b_len = circuit.node_degrees[b] + 1;
                            for ai in 0..a_len {
                                let a_val = scratch[a_off + ai];
                                for bi in 0..b_len {
                                    scratch[offset + ai + bi] =
                                        scratch[offset + ai + bi] ^ a_val.fmul(scratch[b_off + bi]);
                                }
                            }
                        }
                    }
                }
                CircuitNode::Add(a, b) => {
                    let out_deg = circuit.node_degrees[i];
                    let out_len = out_deg + 1;
                    let shift_a = out_deg - circuit.node_degrees[a];
                    let shift_b = out_deg - circuit.node_degrees[b];
                    let a_off = layout.node_offsets[a];
                    let a_len = circuit.node_degrees[a] + 1;
                    let b_off = layout.node_offsets[b];
                    let b_len = circuit.node_degrees[b] + 1;

                    for k in 0..out_len {
                        scratch[offset + k] = E::ZERO;
                    }
                    for k in 0..a_len {
                        scratch[offset + shift_a + k] =
                            scratch[offset + shift_a + k] ^ scratch[a_off + k];
                    }
                    for k in 0..b_len {
                        scratch[offset + shift_b + k] =
                            scratch[offset + shift_b + k] ^ scratch[b_off + k];
                    }
                }
            }
        }

        let out_off = layout.node_offsets[circuit.output];
        let out_len = circuit.node_degrees[circuit.output] + 1;
        let shift = self.d_max - circuit.degree();
        for j in 0..out_len {
            self.accumulators[j + shift] =
                self.accumulators[j + shift] ^ scratch[out_off + j].fmul(chi_power);
        }
    }
}
