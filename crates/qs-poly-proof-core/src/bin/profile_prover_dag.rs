//! Standalone binary for profiling the DAG prover on 1M evaluations.
//!
//! Build and run:
//!   cargo build --release --bin profile-prover-dag --features bin
//!   ./target/release/profile-prover-dag
//!
//! Profile with perf:
//!   perf record ./target/release/profile-prover-dag
//!   perf report
//!
//! Profile with samply:
//!   samply record ./target/release/profile-prover-dag

use std::hint::black_box;
use std::time::Instant;

use rand::{Rng, SeedableRng, rngs::StdRng};

use qs_poly_proof_core::{
    AuthValue,
    fixtures::step_circuit_polynomials,
    gf64::Gf64,
    prover::Prover,
};

fn random_gf64(rng: &mut impl Rng) -> Gf64 {
    Gf64(rng.random::<u64>())
}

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

fn main() {
    let num_evals = 1_000_000;
    let mut rng = StdRng::seed_from_u64(0xbe0c4);

    eprintln!("Setting up {num_evals} evaluations...");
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

    let batch: Vec<(usize, &[AuthValue<Gf64, bool>])> = evals
        .iter()
        .map(|(id, w)| (*id, w.as_slice()))
        .collect();

    eprintln!("Compiling circuits...");
    let mut p = Prover::new(circuits);

    // Reset counter so we only count prover muls.
    #[cfg(feature = "profile-count")]
    qs_poly_proof_core::gf64::GFMUL_COUNT.store(0, std::sync::atomic::Ordering::Relaxed);

    eprintln!("Running prover accumulate on {num_evals} evaluations...");
    let start = Instant::now();
    p.accumulate(black_box(&batch), black_box(chi));
    let elapsed = start.elapsed();

    black_box(&p);

    eprintln!("Done in {elapsed:.3?}");
    eprintln!(
        "{:.1} evals/sec, {:.3} µs/eval",
        num_evals as f64 / elapsed.as_secs_f64(),
        elapsed.as_micros() as f64 / num_evals as f64,
    );
    #[cfg(feature = "profile-count")]
    {
        let mul_count = qs_poly_proof_core::gf64::GFMUL_COUNT.load(std::sync::atomic::Ordering::Relaxed);
        eprintln!("{mul_count} total GF multiplications ({:.1} per eval)", mul_count as f64 / num_evals as f64);
    }
}
