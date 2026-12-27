mod common;

use candor_core::direction::{biproject, layer_quality, refusal_direction};
use candor_core::Error;
use common::*;

#[test]
fn raw_direction_is_the_normalized_difference_of_means() {
    let r = refusal_direction(&[3.0, 0.0, 1.0], &[0.0, 4.0, 1.0], false).unwrap();
    let want = [0.6f32, -0.8, 0.0];
    for (x, w) in r.as_slice().iter().zip(want) {
        assert!((x - w).abs() < 1e-6);
    }
}

#[test]
fn projected_direction_is_unit_and_orthogonal_to_the_answered_mean() {
    let mut rng = Rng(1);
    for d in [8, 256, 2560] {
        // Means share a large common component, as real activations do.
        let base = rng.vec(d);
        let mu_a: Vec<f32> = base.iter().map(|x| 5.0 * x + 0.1 * rng.f32()).collect();
        let mu_h: Vec<f32> = base.iter().map(|x| 6.0 * x + 0.5 * rng.f32()).collect();
        let raw = refusal_direction(&mu_h, &mu_a, false).unwrap();
        let r = refusal_direction(&mu_h, &mu_a, true).unwrap();
        assert!((norm(r.as_slice()) - 1.0).abs() < 1e-6);
        assert!(dot(raw.as_slice(), &mu_a).abs() / norm(&mu_a) > 0.1, "raw r overlaps mu_a");
        assert!(dot(r.as_slice(), &mu_a).abs() / norm(&mu_a) < 1e-6);
    }
}

#[test]
fn biprojected_direction_is_unit_and_orthogonal_to_the_target_layer_mean() {
    let mut rng = Rng(2);
    let d = 512;
    let (mu_h, mu_a, mu_a_target) = (rng.vec(d), rng.vec(d), rng.vec(d));
    let r = refusal_direction(&mu_h, &mu_a, true).unwrap();
    let r2 = biproject(&r, &mu_a_target).unwrap();
    assert!((norm(r2.as_slice()) - 1.0).abs() < 1e-6);
    assert!(dot(r2.as_slice(), &mu_a_target).abs() / norm(&mu_a_target) < 1e-6);
    // Same layer: nothing left to remove.
    let same = biproject(&r, &mu_a).unwrap();
    assert!(dot(same.as_slice(), r.as_slice()) > 1.0 - 1e-6);
}

#[test]
fn degenerate_directions_are_errors() {
    let v = [1.0f32, 2.0, 3.0];
    assert_eq!(refusal_direction(&v, &v, false), Err(Error::ZeroVector));
    // mu_h parallel to mu_a: nothing survives the projection.
    assert_eq!(refusal_direction(&[2.0, 4.0, 6.0], &v, true), Err(Error::ZeroVector));
    assert_eq!(refusal_direction(&v, &[0.0; 3], true), Err(Error::ZeroVector));
    assert!(refusal_direction(&v, &[0.0; 3], false).is_ok());
    assert!(refusal_direction(&v, &[1.0; 2], false).is_err());
    let r = refusal_direction(&[1.0, 0.0, 0.0], &[0.0; 3], false).unwrap();
    assert_eq!(biproject(&r, &[5.0, 0.0, 0.0]), Err(Error::ZeroVector));
}

#[test]
fn layer_quality_matches_hand_computed_values() {
    // Orthogonal, equal length: |r| = sqrt(2) |mu|, cos = 0.
    let q = layer_quality(&[2.0, 0.0], &[0.0, 2.0]).unwrap();
    assert!((q.snr - 2f64.sqrt()).abs() < 1e-12);
    assert!(q.cosine.abs() < 1e-12);
    assert!((q.quality - 2f64.sqrt()).abs() < 1e-12);

    // mu_h = (3, 4), mu_a = (4, 3): |r| = sqrt(2), lengths 5, cos = 24/25.
    let q = layer_quality(&[3.0, 4.0], &[4.0, 3.0]).unwrap();
    assert!((q.snr - 2f64.sqrt() / 5.0).abs() < 1e-12);
    assert!((q.cosine - 0.96).abs() < 1e-12);
    assert!((q.quality - 2f64.sqrt() / 5.0 * 0.04).abs() < 1e-12);

    // Identical means separate nothing.
    assert_eq!(layer_quality(&[1.0, 2.0], &[1.0, 2.0]).unwrap().quality, 0.0);
    assert_eq!(layer_quality(&[1.0, 2.0], &[0.0, 0.0]), Err(Error::ZeroVector));
}
