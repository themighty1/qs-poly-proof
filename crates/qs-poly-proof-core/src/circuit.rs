//! Arithmetic-circuit representation of multivariate constraint polynomials.
//!
//! A DAG of `{Var, Const, Mul, Add}` nodes that represents a constraint
//! polynomial as a factored arithmetic circuit. Intermediate sums are
//! first-class nodes that can feed into multiplications — e.g.
//! `(a + c) · (bf + c)` is 2 multiplications, reusing `c` in both factors.

use crate::ExtField;

/// Index into the node arena.
pub type NodeId = usize;

/// A node in the arithmetic circuit.
#[derive(Debug, Clone, Copy)]
pub enum CircuitNode<E> {
    /// An input variable (leaf). Index into the input slice.
    Var(usize),
    /// A constant scalar (leaf).
    Const(E),
    /// Multiply two sub-expressions. Degree = deg(a) + deg(b).
    Mul(NodeId, NodeId),
    /// Add two sub-expressions. Degree = max(deg(a), deg(b)).
    Add(NodeId, NodeId),
}

/// An arithmetic circuit representing a constraint polynomial.
///
/// Built via [`CircuitBuilder`], then frozen. Stores the node arena in
/// topological order, pre-computed per-node degrees, and the single
/// output node.
#[derive(Debug, Clone)]
pub struct Circuit<E> {
    /// The node arena in topological order (children before parents).
    pub(crate) nodes: Vec<CircuitNode<E>>,
    /// Degree of each node.
    pub(crate) node_degrees: Vec<usize>,
    /// The output node (root). Must evaluate to zero on a satisfying input.
    pub(crate) output: NodeId,
    /// Total degree of the polynomial (= degree of the output node).
    degree: usize,
    /// Number of input variables. Callers size their input slices to this.
    num_vars: usize,
}

impl<E: ExtField> Circuit<E> {
    /// Total degree of the polynomial.
    pub fn degree(&self) -> usize {
        self.degree
    }

    /// Number of nodes in the arena.
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Number of `Mul` nodes (multiplication gates in the circuit).
    pub fn mul_count(&self) -> usize {
        self.nodes
            .iter()
            .filter(|n| matches!(n, CircuitNode::Mul(_, _)))
            .count()
    }

    /// Number of input variables.
    pub fn num_vars(&self) -> usize {
        self.num_vars
    }

    /// Evaluate the circuit on the given input values.
    ///
    /// Returns the output node's value. Zero for a satisfying input.
    pub fn evaluate(&self, values: &[E]) -> E {
        let mut node_vals: Vec<E> = Vec::with_capacity(self.nodes.len());
        for node in &self.nodes {
            let val = match *node {
                CircuitNode::Var(idx) => values[idx],
                CircuitNode::Const(c) => c,
                CircuitNode::Mul(a, b) => node_vals[a].fmul(node_vals[b]),
                CircuitNode::Add(a, b) => node_vals[a] ^ node_vals[b],
            };
            node_vals.push(val);
        }
        node_vals[self.output]
    }
}

// ---------------------------------------------------------------------------
// Circuit builder
// ---------------------------------------------------------------------------

/// Builder for constructing a [`Circuit`].
///
/// Nodes are appended in topological order (children before parents).
/// The builder does NOT deduplicate: if the user creates the same
/// sub-expression twice, it gets two separate nodes. The user is
/// responsible for sharing via explicit `NodeId` reuse.
pub struct CircuitBuilder<E> {
    nodes: Vec<CircuitNode<E>>,
    node_degrees: Vec<usize>,
    max_var: Option<usize>,
}

impl<E: ExtField> CircuitBuilder<E> {
    /// Create an empty builder.
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            node_degrees: Vec::new(),
            max_var: None,
        }
    }

    fn push(&mut self, node: CircuitNode<E>, degree: usize) -> NodeId {
        let id = self.nodes.len();
        self.nodes.push(node);
        self.node_degrees.push(degree);
        id
    }

    /// An input variable (degree 1 in x).
    pub fn var(&mut self, idx: usize) -> NodeId {
        self.max_var = Some(self.max_var.map_or(idx, |m| m.max(idx)));
        self.push(CircuitNode::Var(idx), 1)
    }

    /// A public constant (degree 0 in x).
    pub fn constant(&mut self, val: E) -> NodeId {
        self.push(CircuitNode::Const(val), 0)
    }

    /// Multiply two sub-expressions. Degree = deg(a) + deg(b).
    pub fn mul(&mut self, a: NodeId, b: NodeId) -> NodeId {
        let deg = self.node_degrees[a] + self.node_degrees[b];
        self.push(CircuitNode::Mul(a, b), deg)
    }

    /// Add two sub-expressions. Degree = max(deg(a), deg(b)).
    pub fn add(&mut self, a: NodeId, b: NodeId) -> NodeId {
        let deg = self.node_degrees[a].max(self.node_degrees[b]);
        self.push(CircuitNode::Add(a, b), deg)
    }

    /// Freeze the circuit, declaring `output` as the root.
    pub fn build(self, output: NodeId) -> Circuit<E> {
        let degree = self.node_degrees[output];
        let num_vars = self.max_var.map_or(0, |m| m + 1);

        Circuit {
            nodes: self.nodes,
            node_degrees: self.node_degrees,
            output,
            degree,
            num_vars,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mpz_core::Block;

    #[test]
    fn test_circuit_evaluate() {
        let mut cb = CircuitBuilder::<Block>::new();
        let a = cb.var(0);
        let b = cb.var(1);
        let c = cb.var(2);
        let ab = cb.mul(a, b);
        let out = cb.add(ab, c);
        let circuit = cb.build(out);

        assert_eq!(circuit.degree(), 2);
        assert_eq!(circuit.mul_count(), 1);
        assert_eq!(circuit.num_vars(), 3);

        // 1·1 + 1 = 0 in GF(2)
        assert_eq!(
            circuit.evaluate(&[Block::ONE, Block::ONE, Block::ONE]),
            Block::ZERO,
        );

        // 1·1 + 0 = 1 ≠ 0
        assert_ne!(
            circuit.evaluate(&[Block::ONE, Block::ONE, Block::ZERO]),
            Block::ZERO,
        );
    }
}
