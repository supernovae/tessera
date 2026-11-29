//! Selection and ROCm parity tests for F32 matmuls.

use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::Platform;
use tessera_graph::Dim;
use tessera_graph::DimName::Rows;
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::named;
use tessera_lower::{Device, Limits, Pins, Settings, explain, lower};
use tessera_rocm_linear as _;
use tessera_run::open;
use tessera_run::testing::runs;
use tessera_testkit::graphs::linear;
use tessera_testkit::{Noise, max_abs_diff};

fn rocm_dev() -> Device {
    let mut plat = Platform::assumed(Limits {
        group_bytes: 64 * 1024,
        ..Limits::assumed()
    });
    plat.backend = "rocm".into();
    plat.arch = "gfx1151".into();
    plat.name = "Radeon 8060S Graphics".into();
    plat.units = 40;
    plat.bandwidth = 256e9;
    Device::guess(&Settings::default()).on(plat)
}

#[test]
fn rocm_f32_mm_selection() {
    let dev = rocm_dev();
    for (m, n, k, want) in [
        (1u64, 32u64, 2304u64, "rocm_gemv_f32"),
        (1, 24, 2304, "rocm_gemv_f32"),
        (2, 24, 2304, "rocm_mm_f32_sk"),
        (2048, 32, 2304, "rocm_mm_f32"),
        (4096, 24, 2304, "rocm_mm_f32"),
    ] {
        let g = linear(&[Dim::bounded(Rows, m)], k, n);
        let rep = explain(&g, 0, &[(Rows, m)], &dev).unwrap();
        assert!(!rep.has_fallbacks(), "m={m} n={n} k={k}: {}", rep.format(5));
        let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        assert_eq!(plan.steps[0].kernel.name(), want, "m={m} n={n} k={k}");
    }
    let q4 = named("q4_0").unwrap();
    let q4_dev = dev.pinned(Pins::all(q4));
    for (m, n, k, want) in [
        (1u64, 2560u64, 2560u64, "rocm_gemv_q4_0"),
        (8, 2560, 2560, "rocm_mm_q4_0_sk"),
        (32, 2560, 2560, "rocm_mm_q4_0_sk"),
        (64, 2560, 2560, "rocm_mm_q4_0"),
        (256, 2560, 2560, "rocm_mm_q4_0"),
    ] {
        let g = linear(&[Dim::bounded(Rows, m)], k, n);
        let rep = explain(&g, 0, &[(Rows, m)], &q4_dev).unwrap();
        assert!(!rep.has_fallbacks(), "q4_0 m={m}: {}", rep.format(5));
        let plan = lower(&g, 0, &[(Rows, m)], &q4_dev).unwrap();
        assert_eq!(plan.steps[0].kernel.name(), want, "q4_0 m={m}");
    }
    let bf16 = named("bf16").unwrap();
    let bf16_dev = rocm_dev().pinned(Pins::all(bf16));
    for (m, n, k, want) in [
        (1u64, 6144u64, 2560u64, "rocm_gemv_bf16"),
        (4, 2560, 6144, "rocm_mm_bf16_sk"),
        (8, 2560, 6144, "rocm_mm_bf16_sk"),
    ] {
        let g = linear(&[Dim::bounded(Rows, m)], k, n);
        let rep = explain(&g, 0, &[(Rows, m)], &bf16_dev).unwrap();
        assert!(
            !rep.has_fallbacks(),
            "bf16 m={m} n={n} k={k}: {}",
            rep.format(5)
        );
        let plan = lower(&g, 0, &[(Rows, m)], &bf16_dev).unwrap();
        assert_eq!(plan.steps[0].kernel.name(), want, "bf16 m={m} n={n} k={k}");
    }
}

#[test]
fn rocm_f32_mm_parity() {
    if picked() != Some(Backend::Rocm) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Rocm)) else {
        return;
    };
    let probe_g = linear(&[Dim::bounded(Rows, 1)], 64, 32);
    let probe = lower(&probe_g, 0, &[(Rows, 1)], &Device::guess(&settings)).unwrap();
    let platform = open(probe, &settings).unwrap().platform();
    let dev = Device::guess(&settings).on(platform);

    let mut draws = Noise(0xF32A_2026);
    for (m, n, k, want) in [
        (1u64, 32u64, 2304u64, "rocm_gemv_f32"),
        (1, 160, 128, "rocm_gemv_f32"),
        (2, 24, 2304, "rocm_mm_f32_sk"),
        (1024, 32, 2304, "rocm_mm_f32"),
    ] {
        let g = linear(&[Dim::bounded(Rows, m)], k, n);
        let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        assert_eq!(plan.steps[0].kernel.name(), want, "m={m} n={n} k={k}");
        let x_data: Vec<f32> = (0..(m * k)).map(|_| draws.draw() * 0.25).collect();
        let w_data: Vec<f32> = (0..(n * k)).map(|_| draws.draw() * 0.25).collect();
        let x = Tensor::f32(vec![m as usize, k as usize], x_data);
        let w = Tensor::f32(vec![n as usize, k as usize], w_data);
        let want_out = run(&g, std::slice::from_ref(&w), 0, std::slice::from_ref(&x)).unwrap();

        let mut rt = open(plan, &settings).unwrap();
        rt.load(0, w.view()).unwrap();
        let got = rt.run(&[x.view()]).unwrap().remove(0);
        let diff = max_abs_diff(got.floats().unwrap(), want_out[0].floats().unwrap());
        assert!(diff < 1e-3, "m={m} n={n} k={k} diff={diff}");
    }
    let q4 = named("q4_0").unwrap();
    let q4_dev = dev.pinned(Pins::all(q4));
    for (m, n, k) in [(1u64, 256u64, 512u64), (8, 256, 512), (64, 256, 512)] {
        let g = linear(&[Dim::bounded(Rows, m)], k, n);
        let plan = lower(&g, 0, &[(Rows, m)], &q4_dev).unwrap();
        assert!(plan.steps[0].kernel.name().contains("q4_0"), "m={m}");
        let x_data: Vec<f32> = (0..(m * k)).map(|_| draws.draw() * 0.25).collect();
        let raw: Vec<f32> = (0..(n * k)).map(|_| draws.draw() * 0.5).collect();
        let w_data = q4.roundtrip(&raw);
        let x = Tensor::f32(vec![m as usize, k as usize], x_data);
        let w = Tensor::f32(vec![n as usize, k as usize], w_data);
        let want_out = run(&g, std::slice::from_ref(&w), 0, std::slice::from_ref(&x)).unwrap();

        let mut rt = open(plan, &settings).unwrap();
        rt.load(0, w.view()).unwrap();
        let got = rt.run(&[x.view()]).unwrap().remove(0);
        let diff = max_abs_diff(got.floats().unwrap(), want_out[0].floats().unwrap());
        assert!(diff < 1e-2, "q4_0 m={m} n={n} k={k} diff={diff}");
    }
}
