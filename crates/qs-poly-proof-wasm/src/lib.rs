//! Browser-facing wrapper for the DAG prover profiler.
//!
//! Exposes [`run_profile`] to JavaScript: it does the same work as
//! `profile_prover_dag.rs` (setup → compile → accumulate over N random
//! evaluations of the step-circuit fixtures) and reports timings measured
//! with `performance.now()`.
//!
//! Build with:
//!   wasm-pack build --target web --release --out-dir ../../web/pkg

use std::hint::black_box;

use rand::{Rng, SeedableRng, rngs::StdRng};
use wasm_bindgen::prelude::*;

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

/// Result of one profiling run, readable directly from JS.
#[wasm_bindgen]
pub struct ProfileResult {
    /// Number of evaluations that were accumulated.
    pub num_evals: u32,
    /// Wall-clock milliseconds spent generating the random evaluation batch.
    pub setup_ms: f64,
    /// Wall-clock milliseconds spent compiling the polynomials into the DAG.
    pub compile_ms: f64,
    /// Wall-clock milliseconds spent in `Prover::accumulate`.
    pub accumulate_ms: f64,
    /// Throughput: evaluations per second, based on accumulate time only.
    pub evals_per_sec: f64,
    /// Per-evaluation cost in microseconds, based on accumulate time only.
    pub us_per_eval: f64,
}

#[wasm_bindgen(start)]
pub fn init() {
    console_error_panic_hook::set_once();
}

fn now_ms() -> f64 {
    web_sys::window()
        .expect("no global window")
        .performance()
        .expect("no performance object")
        .now()
}

/// Run the DAG prover profile and return timings.
///
/// This is the wasm equivalent of `src/bin/profile_prover_dag.rs`.
#[wasm_bindgen]
pub fn run_profile(num_evals: u32) -> ProfileResult {
    let num_evals_usize = num_evals as usize;
    let mut rng = StdRng::seed_from_u64(0xbe0c4);

    // ---- setup ----
    let t0 = now_ms();
    let (circuits, counts) = step_circuit_polynomials::<Gf64>();
    let circuit_num_vars: Vec<usize> = circuits.iter().map(|c| c.num_vars()).collect();

    // Weighted pool reflecting per-CPU-step instantiation counts.
    let weighted_pool: Vec<usize> = counts
        .iter()
        .enumerate()
        .flat_map(|(i, &c)| std::iter::repeat(i).take(c))
        .collect();

    let evals: Vec<(usize, Vec<AuthValue<Gf64, bool>>)> = (0..num_evals_usize)
        .map(|_| {
            let poly_id = weighted_pool[rng.random::<u64>() as usize % weighted_pool.len()];
            let witness = build_witness(circuit_num_vars[poly_id], &mut rng);
            (poly_id, witness)
        })
        .collect();

    let chi = random_gf64(&mut rng);

    let batch: Vec<(usize, &[AuthValue<Gf64, bool>])> =
        evals.iter().map(|(id, w)| (*id, w.as_slice())).collect();
    let t1 = now_ms();

    // ---- compile ----
    let mut p = Prover::new(circuits);
    let t2 = now_ms();

    // ---- accumulate ----
    let t3 = now_ms();
    p.accumulate(black_box(&batch), black_box(chi));
    black_box(&p);
    let t4 = now_ms();

    let setup_ms = t1 - t0;
    let compile_ms = t2 - t1;
    let accumulate_ms = t4 - t3;
    let evals_per_sec = (num_evals_usize as f64) / (accumulate_ms / 1000.0);
    let us_per_eval = (accumulate_ms * 1000.0) / num_evals_usize as f64;

    ProfileResult {
        num_evals,
        setup_ms,
        compile_ms,
        accumulate_ms,
        evals_per_sec,
        us_per_eval,
    }
}
