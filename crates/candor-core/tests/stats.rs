mod common;

use candor_core::stats::{winsorize, RunningMean};
use candor_core::Error;
use common::*;

#[test]
fn running_mean_matches_a_direct_f64_mean() {
    let mut rng = Rng(3);
    let (n, d) = (128, 64);
    let samples: Vec<Vec<f32>> = (0..n).map(|_| rng.vec(d)).collect();
    let mut m = RunningMean::new(d);
    for s in &samples {
        m.push(s).unwrap();
    }
    assert_eq!((m.count(), m.dim()), (n as u64, d));
    for (j, got) in m.mean().iter().enumerate() {
        let want = samples.iter().map(|s| s[j] as f64).sum::<f64>() / n as f64;
        assert!((*got as f64 - want).abs() < 1e-7);
    }
}

#[test]
fn running_mean_keeps_small_differences_on_a_large_offset() {
    // 1000 +- 0.001 alternating: an f32 running sum would lose the detail.
    let mut m = RunningMean::new(1);
    for i in 0..100_000 {
        m.push(&[if i % 2 == 0 { 1000.001 } else { 999.999 }]).unwrap();
    }
    let want = (1000.001f32 as f64 + 999.999f32 as f64) / 2.0;
    assert!((m.mean()[0] as f64 - want).abs() < 1e-4);
}

#[test]
fn running_mean_rejects_bad_samples_without_changing() {
    let mut m = RunningMean::new(2);
    assert_eq!(m.mean(), vec![0.0, 0.0]);
    m.push(&[1.0, 3.0]).unwrap();
    assert_eq!(m.push(&[f32::NAN, 0.0]), Err(Error::NonFinite));
    assert!(m.push(&[1.0]).is_err());
    assert_eq!((m.count(), m.mean()), (1, vec![1.0, 3.0]));
}

#[test]
fn winsorize_clamps_outliers_and_keeps_signs() {
    // Magnitudes 0..=200; the 0.995 quantile is rank 199.
    let mut x: Vec<f32> = (0..=200).map(|i| if i % 2 == 0 { i as f32 } else { -(i as f32) }).collect();
    let t = winsorize(&mut x, 0.995).unwrap();
    assert_eq!(t, 199.0);
    assert_eq!(x[200], 199.0);
    assert_eq!(x[199], -199.0);
    assert_eq!(x[198], 198.0);
    assert_eq!(x[1], -1.0);
}

#[test]
fn winsorize_tames_one_huge_activation() {
    let mut rng = Rng(4);
    let mut x = rng.vec(2560);
    x[7] = -5000.0;
    let t = winsorize(&mut x, 0.995).unwrap();
    assert!(t <= 1.0);
    assert_eq!(x[7], -t);
    assert!(x.iter().all(|v| v.abs() <= t));
}

#[test]
fn winsorize_edge_cases() {
    let mut x = vec![1.0f32, -7.0, 3.0];
    assert_eq!(winsorize(&mut x, 1.0).unwrap(), 7.0);
    assert_eq!(x, vec![1.0, -7.0, 3.0]);
    assert_eq!(winsorize(&mut [], 0.995).unwrap(), 0.0);
    assert!(winsorize(&mut x, 0.0).is_err());
    assert!(winsorize(&mut x, 1.5).is_err());
    assert_eq!(winsorize(&mut [f32::NAN], 0.5), Err(Error::NonFinite));
}
