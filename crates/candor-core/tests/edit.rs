//! Milestone 0 acceptance tests (DESIGN.md section 9) and the claims of the
//! "design consequence" in section 3.4.

mod common;

use candor_core::edit::{ablate_norm_preserving, ablate_plain, RankOne};
use candor_core::{Error, Matrix, Unit};
use common::*;

const SHAPES: [(usize, usize); 4] = [(6, 5), (5, 9), (64, 48), (96, 160)];

fn case(seed: u64, rows: usize, cols: usize) -> (Matrix, Unit) {
    let mut rng = Rng(seed);
    let w = rng.matrix(rows, cols);
    let r = Unit::new(&rng.vec(rows)).unwrap();
    (w, r)
}

// --- Milestone 0, criterion 1 ---

#[test]
fn plain_edit_removes_the_direction_at_alpha_one() {
    for (seed, &(rows, cols)) in SHAPES.iter().enumerate() {
        let (w, r) = case(seed as u64, rows, cols);
        let before = norm64(&w.left_mul(r.as_slice()).unwrap());
        let edited = ablate_plain(&w, &r, 1.0).unwrap();
        let after = norm64(&edited.left_mul(r.as_slice()).unwrap());
        assert!(before > 0.1, "test matrix should write along r");
        assert!(after < 1e-6 * before, "{rows}x{cols}: |r^T W'| = {after}, was {before}");
    }
}

#[test]
fn plain_edit_scales_the_direction_by_one_minus_alpha() {
    let (w, r) = case(10, 64, 48);
    let before = w.left_mul(r.as_slice()).unwrap();
    for alpha in [0.0f32, 0.25, 0.5, 1.5] {
        let after = ablate_plain(&w, &r, alpha).unwrap().left_mul(r.as_slice()).unwrap();
        for (a, b) in after.iter().zip(&before) {
            assert!((a - (1.0 - alpha as f64) * b).abs() < 1e-5, "alpha {alpha}");
        }
    }
    assert_eq!(ablate_plain(&w, &r, 0.0).unwrap(), w);
}

#[test]
fn plain_edit_leaves_orthogonal_outputs_alone_and_is_idempotent() {
    let (w, r) = case(11, 64, 48);
    let edited = ablate_plain(&w, &r, 1.0).unwrap();
    // Any u orthogonal to r reads the same from W and W'.
    let mut rng = Rng(99);
    let mut u = rng.vec(64);
    let c = dot(&u, r.as_slice());
    for (x, &ri) in u.iter_mut().zip(r.as_slice()) {
        *x -= (c * ri as f64) as f32;
    }
    let (a, b) = (w.left_mul(&u).unwrap(), edited.left_mul(&u).unwrap());
    for (x, y) in a.iter().zip(&b) {
        assert!((x - y).abs() < 1e-5);
    }
    let twice = ablate_plain(&edited, &r, 1.0).unwrap();
    assert!(max_abs_diff(&edited, &twice) < 1e-6);
}

// --- Milestone 0, criterion 2 ---

#[test]
fn norm_preserving_edit_keeps_row_lengths() {
    for (seed, &(rows, cols)) in SHAPES.iter().enumerate() {
        let (w, r) = case(20 + seed as u64, rows, cols);
        for alpha in [0.3f32, 1.0, 1.7] {
            let edited = ablate_norm_preserving(&w, &r, alpha).unwrap();
            assert!(max_abs_diff(&w, &edited) > 1e-3, "edit should change W");
            for i in 0..rows {
                let (d, n) = (norm(w.row(i)), norm(edited.row(i)));
                assert!((d - n).abs() < 1e-6 * d, "{rows}x{cols} row {i}: {d} -> {n}");
            }
        }
    }
}

#[test]
fn norm_preserving_edit_keeps_a_zero_row_zero() {
    let (w, r) = case(30, 8, 6);
    let mut data = w.clone().into_vec();
    data[12..18].fill(0.0); // row 2
    let w = Matrix::from_vec(8, 6, data).unwrap();
    let edited = ablate_norm_preserving(&w, &r, 1.0).unwrap();
    assert!(edited.as_slice().iter().all(|x| x.is_finite()));
    assert!(edited.row(2).iter().all(|&x| x == 0.0));
    for i in (0..8).filter(|&i| i != 2) {
        assert!((norm(w.row(i)) - norm(edited.row(i))).abs() < 1e-6);
    }
}

#[test]
fn norm_preserving_edit_at_alpha_zero_is_the_identity() {
    let (w, r) = case(31, 64, 48);
    let edited = ablate_norm_preserving(&w, &r, 0.0).unwrap();
    assert!(max_abs_diff(&w, &edited) < 1e-6);
}

// --- Milestone 0, criterion 3 ---

#[test]
fn lora_form_equals_direct_edit() {
    for (seed, &(rows, cols)) in SHAPES.iter().enumerate() {
        let (w, r) = case(40 + seed as u64, rows, cols);
        for alpha in [0.4f32, 1.0, 1.3] {
            let direct = ablate_plain(&w, &r, alpha).unwrap();
            let lora = RankOne::plain(&w, &r, alpha).unwrap();
            assert_eq!((lora.b.len(), lora.a.len()), (rows, cols));
            let via_lora = lora.apply(&w, 1.0).unwrap();
            let diff = max_abs_diff(&direct, &via_lora);
            assert!(diff < 1e-6, "{rows}x{cols} alpha {alpha}: differs by {diff}");
        }
    }
}

#[test]
fn lora_scale_acts_as_the_strength() {
    // llama.cpp gives an adapter one overall scale: an adapter built at
    // alpha 1 and applied at scale s is the plain edit at alpha s.
    let (w, r) = case(50, 64, 48);
    let lora = RankOne::plain(&w, &r, 1.0).unwrap();
    for s in [0.0f32, 0.35, 1.0] {
        let diff = max_abs_diff(&lora.apply(&w, s).unwrap(), &ablate_plain(&w, &r, s).unwrap());
        assert!(diff < 1e-6, "scale {s}: differs by {diff}");
    }
}

// --- DESIGN.md section 3.4, "design consequence" ---

#[test]
fn plain_edit_is_rank_one_and_norm_preserving_is_not() {
    let (w, r) = case(60, 12, 10);
    let plain = ablate_plain(&w, &r, 1.0).unwrap();
    let kept = ablate_norm_preserving(&w, &r, 1.0).unwrap();
    assert_eq!(rank_of_diff(&plain, &w, 1e-5), 1);
    assert_eq!(rank_of_diff(&kept, &w, 1e-5), 10, "the change should be full rank");
}

#[test]
fn norm_preserving_edit_puts_a_little_of_the_direction_back() {
    let (w, r) = case(61, 96, 160);
    let before = norm64(&w.left_mul(r.as_slice()).unwrap());
    let after = norm64(
        &ablate_norm_preserving(&w, &r, 1.0).unwrap().left_mul(r.as_slice()).unwrap(),
    );
    println!("|r^T W| = {before:.4}, after norm-preserving edit = {after:.4}");
    assert!(after > 1e-4 * before, "not exactly zero");
    assert!(after < 0.5 * before, "but mostly removed");
}

// --- errors ---

#[test]
fn bad_inputs_are_rejected() {
    let (w, r) = case(70, 6, 5);
    let short = Unit::new(&[1.0, 2.0]).unwrap();
    let mismatch = Error::DimensionMismatch { expected: 6, found: 2 };
    assert_eq!(ablate_plain(&w, &short, 1.0), Err(mismatch.clone()));
    assert_eq!(ablate_norm_preserving(&w, &short, 1.0), Err(mismatch.clone()));
    assert_eq!(RankOne::plain(&w, &short, 1.0), Err(mismatch));
    assert_eq!(ablate_plain(&w, &r, f32::NAN), Err(Error::NonFinite));
    assert_eq!(Unit::new(&[0.0; 4]), Err(Error::ZeroVector));
    assert_eq!(Unit::new(&[1.0, f32::INFINITY]), Err(Error::NonFinite));
    assert!(Matrix::from_vec(2, 3, vec![0.0; 5]).is_err());
}
