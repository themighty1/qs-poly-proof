//! Prover benchmarks — DAG vs Lagrange backend.
//!
//! Run a specific backend by filtering with Criterion:
//!   cargo bench --bench prover -- dag
//!   cargo bench --bench prover -- lagrange
//!
//! Or run both with:
//!   cargo bench --bench prover

use criterion::{BenchmarkId, Criterion, black_box, criterion_group, criterion_main};
use qs_poly_proof_core::{
    AuthValue,
    circuit::Circuit,
    fixtures::step_circuit_polynomials,
    gf64::Gf64,
    prover::Prover,
};
use rand::{Rng, SeedableRng, rngs::StdRng};

fn random_gf64(rng: &mut impl Rng) -> Gf64 {
    Gf64(rng.random::<u64>())
}

/// Build a random bool witness of the given length. Not guaranteed to
/// satisfy the constraint — the bench measures prover throughput, not
/// proof validity.
fn build_witness(
    n_vars: usize,
    rng: &mut StdRng,
) -> Vec<AuthValue<Gf64, bool>> {
    (0..n_vars)
        .map(|_| AuthValue {
            value: rng.random::<bool>(),
            mac: random_gf64(rng),
        })
        .collect()
}

struct TestData {
    /// The 12 fixture circuits.
    circuits: Vec<Circuit<Gf64>>,
    /// Pre-generated evaluations: (poly_id, witness).
    evals: Vec<(usize, Vec<AuthValue<Gf64, bool>>)>,
    /// Batching challenge.
    chi: Gf64,
}

fn setup(num_evals: usize) -> TestData {
    let mut rng = StdRng::seed_from_u64(0xbe0c4);

    let (circuits, counts) = step_circuit_polynomials::<Gf64>();
    let circuit_num_vars: Vec<usize> = circuits.iter().map(|c| c.num_vars()).collect();

    // Weighted pool reflecting per-CPU-step instantiation counts.
    let weighted_pool: Vec<usize> = counts
        .iter()
        .enumerate()
        .flat_map(|(i, &c)| std::iter::repeat(i).take(c))
        .collect();

    let evals: Vec<(usize, Vec<AuthValue<Gf64, bool>>)> = (0..num_evals)
        .map(|_| {
            let poly_id = weighted_pool[rng.random::<u64>() as usize % weighted_pool.len()];
            let witness = build_witness(circuit_num_vars[poly_id], &mut rng);
            (poly_id, witness)
        })
        .collect();

    let chi = random_gf64(&mut rng);

    TestData { circuits, evals, chi }
}

fn bench_dag(c: &mut Criterion) {
    let mut group = c.benchmark_group("dag");
    group.sample_size(10);
    group.measurement_time(std::time::Duration::from_secs(10));

    for &num_evals in &[1_000_000, 2_000_000, 3_000_000, 4_000_000, 5_000_000,
                        6_000_000, 7_000_000, 8_000_000, 9_000_000, 10_000_000] {
        let data = setup(num_evals);

        let batch: Vec<(usize, &[AuthValue<Gf64, bool>])> = data
            .evals
            .iter()
            .map(|(id, w)| (*id, w.as_slice()))
            .collect();

        let mut p = Prover::new(data.circuits.clone());

        group.bench_with_input(
            BenchmarkId::new("accumulate", num_evals),
            &num_evals,
            |bench, _| {
                bench.iter(|| {
                    p.reset();
                    p.accumulate(black_box(&batch), black_box(data.chi));
                    black_box(&p);
                });
            },
        );
    }

    group.finish();
}

criterion_group!(benches, bench_dag);
criterion_main!(benches);
