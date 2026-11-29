//! RDNA 3/3.5 ROCm GEMV and WMMA GEMM rules.

use std::sync::OnceLock;
use tessera_device::{Backend, f32_only, flatten_for, rocm_rule};
use tessera_device_linear::epi::{
    MatmulBase, MmDims, check_mm_base, epi_accepts, gemv_epilogue, gemv_launch, gemv_load_for,
    has_bias2, has_other, match_epi_site, pick_divisor, push_epi_reads, rocm_o_bf16,
};
use tessera_device_linear::mm::mm_draft;
use tessera_device_linear::{THREADS, WARPS, rocm_needs, weight_x_accepts};
use tessera_graph::{Act, Op, Order, Stage};
use tessera_lower::form::Load as Stored;
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Ops, Shape, Source, Step, T, Term, Tree};

const ROCM_LINEAR: &str = concat!(
    include_str!("rocm_linear.cu"),
    "\n",
    include_str!("rocm_f32_mm.cu")
);
const MM_THREADS: usize = 128;

pub(crate) fn rocm_linear_source() -> &'static str {
    static ROCM: OnceLock<&'static str> = OnceLock::new();
    ROCM.get_or_init(|| flatten_for(Backend::Rocm, "rocm_linear.kernel", ROCM_LINEAR))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RocmGemvKind {
    Bf16,
    Bf16R4,
    Bf16R2,
    Bf16Narrow,
    Bf16Narrow4,
    F32,
    F32Narrow,
    Int4,
    Q4_0,
    Mxfp8,
}

impl RocmGemvKind {
    fn entry(self) -> &'static str {
        match self {
            RocmGemvKind::Bf16 => "rocm_gemv_bf16",
            RocmGemvKind::Bf16R4 => "rocm_gemv_bf16_r4",
            RocmGemvKind::Bf16R2 => "rocm_gemv_bf16_r2",
            RocmGemvKind::Bf16Narrow => "rocm_gemv_bf16_narrow",
            RocmGemvKind::Bf16Narrow4 => "rocm_gemv_bf16_narrow4",
            RocmGemvKind::F32 => "rocm_gemv_f32",
            RocmGemvKind::F32Narrow => "rocm_gemv_f32_narrow",
            RocmGemvKind::Int4 => "rocm_gemv_int4",
            RocmGemvKind::Q4_0 => "rocm_gemv_q4_0",
            RocmGemvKind::Mxfp8 => "rocm_gemv_mxfp8",
        }
    }

    fn name(self) -> &'static str {
        match self {
            RocmGemvKind::Bf16
            | RocmGemvKind::Bf16R4
            | RocmGemvKind::Bf16R2
            | RocmGemvKind::Bf16Narrow
            | RocmGemvKind::Bf16Narrow4 => "rocm_gemv_bf16",
            RocmGemvKind::F32 | RocmGemvKind::F32Narrow => "rocm_gemv_f32",
            RocmGemvKind::Int4 => "rocm_gemv_int4_g32",
            RocmGemvKind::Q4_0 => "rocm_gemv_q4_0",
            RocmGemvKind::Mxfp8 => "rocm_gemv_mxfp8",
        }
    }

    fn smem(self) -> usize {
        match self {
            RocmGemvKind::Bf16 | RocmGemvKind::Bf16R2 | RocmGemvKind::F32 => 0,
            RocmGemvKind::Bf16R4 => 8 * 4,
            RocmGemvKind::Bf16Narrow | RocmGemvKind::F32Narrow => WARPS * 4,
            RocmGemvKind::Bf16Narrow4 => 4 * 4,
            RocmGemvKind::Int4 | RocmGemvKind::Q4_0 => 2 * 144 * 4,
            RocmGemvKind::Mxfp8 => (2 * 264 + 256) * 4,
        }
    }

    fn threads(self) -> usize {
        match self {
            RocmGemvKind::Bf16Narrow | RocmGemvKind::Bf16R4 | RocmGemvKind::F32Narrow => THREADS,
            RocmGemvKind::Bf16Narrow4 | RocmGemvKind::F32 => MM_THREADS,
            _ => 64,
        }
    }

    fn groups(self, n: usize) -> usize {
        match self {
            RocmGemvKind::Bf16Narrow | RocmGemvKind::Bf16Narrow4 | RocmGemvKind::F32Narrow => n,
            RocmGemvKind::Bf16R2 | RocmGemvKind::Bf16R4 => n.div_ceil(2),
            RocmGemvKind::F32 => n.div_ceil(4),
            _ => n.div_ceil(16),
        }
    }

    fn has_epi_args(self) -> bool {
        !matches!(self, RocmGemvKind::Mxfp8)
    }

    fn is_bf16(self) -> bool {
        matches!(
            self,
            RocmGemvKind::Bf16
                | RocmGemvKind::Bf16R4
                | RocmGemvKind::Bf16R2
                | RocmGemvKind::Bf16Narrow
                | RocmGemvKind::Bf16Narrow4
        )
    }

    fn trip(self) -> Ops {
        let base = Ops {
            loads: 1.0,
            width: 16.0,
            fresh: 1.0,
            ..Ops::default()
        };
        match self {
            k if k.is_bf16() => Ops {
                float: 8.0,
                int: 4.0,
                ..base
            },
            RocmGemvKind::F32 | RocmGemvKind::F32Narrow => Ops { float: 4.0, ..base },
            RocmGemvKind::Int4 | RocmGemvKind::Q4_0 => Ops {
                float: 32.0,
                int: 32.0,
                shared: 16.0,
                ..base
            },
            RocmGemvKind::Mxfp8 => Ops {
                float: 32.0,
                int: 16.0,
                shared: 16.0,
                e4m3: 32.0,
                ..base
            },
            _ => unreachable!(),
        }
    }
}

/// RDNA 3/3.5 streaming decode GEMV kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.kind.name(),
    sizes = [1, self.n, self.k],
    work = self.n * self.k,
    accepts = gemv_accepts,
    emits = f32_only,
    needs = rocm_needs(self.kind.smem(), self.kind.threads(), false),
    order = Order::PerConfig,
    source = Source::rocm(rocm_linear_source(), self.kind.entry()),
    launches = gemv_launches,
    shape = Shape::Grid { across: self.kind.groups(self.n), down: 1, threads: self.kind.threads() },
    load = gemv_load,
    unproven,
)]
struct RocmGemv {
    n: usize,
    k: usize,
    mode: u32,
    a: f32,
    b: f32,
    kind: RocmGemvKind,
    form: &'static dyn Stored,
}

fn gemv_has_other(mode: u32) -> bool {
    mode >= 4
}

fn gemv_accepts(k: &RocmGemv, input: usize, form: &dyn Stored) -> bool {
    if gemv_has_other(k.mode) && input == 2 {
        return form.name() == "f32";
    }
    weight_x_accepts(input, false, k.form, form)
}

fn gemv_load(k: &RocmGemv, _: usize) -> Option<Load> {
    let step = match k.kind {
        RocmGemvKind::Bf16 | RocmGemvKind::Bf16R2 => 256.0,
        RocmGemvKind::Bf16Narrow | RocmGemvKind::Bf16R4 => 2048.0,
        RocmGemvKind::F32 => 128.0,
        RocmGemvKind::Bf16Narrow4
        | RocmGemvKind::F32Narrow
        | RocmGemvKind::Int4
        | RocmGemvKind::Q4_0
        | RocmGemvKind::Mxfp8 => 1024.0,
    };
    let mut load = gemv_load_for(
        k.form,
        [k.n, k.k],
        [k.kind.groups(k.n), k.kind.threads()],
        (k.k as f64 / step).max(1.0),
        k.kind.trip(),
        [4, 4],
    )?;
    if gemv_has_other(k.mode) {
        load.reads.push((4 * k.n) as f64);
    }
    Some(load)
}

fn gemv_launches(k: &RocmGemv, step: &Step) -> Vec<Launch> {
    let shape = k.shape().expect("a grid");
    if !k.kind.has_epi_args() {
        return gemv_launch(shape, k.n, k.k, None, step);
    }
    let other = if gemv_has_other(k.mode) {
        step.read(2)
    } else {
        step.read(0)
    };
    let args = vec![
        step.read(0),
        step.read(1),
        other,
        step.out(),
        Arg::count(k.n),
        Arg::count(k.k),
        Arg::value(&k.mode),
        Arg::value(&k.a),
        Arg::value(&k.b),
    ];
    vec![Launch { args, shape }]
}

fn rocm_gemv_epi(tree: &Tree, at: T) -> Option<(T, u32, f32, f32, Option<T>)> {
    let node = tree.node(at);
    if node.form.name() != "f32" {
        return None;
    }
    if node.term == Term::Stage(Stage::Mul)
        && let Some(&b) = node.args.get(1)
    {
        let a = node.args[0];
        for (cand, other) in [(a, b), (b, a)] {
            if cand == other || tree.root(cand) || tree.node(other).form.name() != "f32" {
                continue;
            }
            if tree.node(other).shape != node.shape {
                continue;
            }
            let cnode = tree.node(cand);
            let mode = match cnode.term {
                Term::Stage(Stage::Act(Act::Sigmoid)) => 4,
                Term::Stage(Stage::Act(Act::Tanh)) => 5,
                _ => continue,
            };
            let mat = cnode.args[0];
            if mat != other && !tree.root(mat) && tree.node(mat).term == Term::Op(Op::Matmul) {
                return Some((mat, mode, 1.0, 1.0, Some(other)));
            }
        }
    }
    if node.term == Term::Stage(Stage::Act(Act::Tanh)) {
        let mat = node.args[0];
        if !tree.root(mat) {
            return Some((mat, 3, 1.0, 1.0, None));
        }
    }
    let (mat, mode, a, b) = gemv_epilogue(tree, at)?;
    Some((mat, mode, a, b, None))
}

fn check_gemv(
    tree: &Tree,
    mat: T,
    mode: u32,
    a: f32,
    b: f32,
    other: Option<T>,
) -> Option<Result<Vec<Draft>, String>> {
    let node = tree.node(mat);
    if node.term != Term::Op(Op::Matmul) {
        return None;
    }
    let (x, w) = (node.args[0], node.args[1]);
    let [n, k] = tree.node(w).shape[..] else {
        return None;
    };
    if tree.elements(x) != k || n == 0 {
        return None;
    }
    if let Some(o) = other
        && tree.elements(o) != n
    {
        return None;
    }
    if node.form.name() != "f32" || tree.node(x).form.name() != "f32" || !tree.leaf(w) {
        return Some(Err("rocm_gemv requires f32 io and leaf weight".into()));
    }
    let form = tree.node(w).form;
    let kind = match form.name() {
        "bf16" if k.is_multiple_of(8) && n <= 128 && k >= 1024 => RocmGemvKind::Bf16Narrow,
        "bf16" if k.is_multiple_of(8) && n <= 512 && k >= 1024 => RocmGemvKind::Bf16Narrow4,
        "bf16" if k.is_multiple_of(8) && k >= 1024 && n <= 4096 => RocmGemvKind::Bf16R4,
        "bf16" if k.is_multiple_of(8) && k >= 256 && n <= 2048 => RocmGemvKind::Bf16R2,
        "bf16" if k.is_multiple_of(8) => RocmGemvKind::Bf16,
        "bf16" => return Some(Err(format!("k={k} is not a multiple of 8 for bf16"))),
        "f32" if k.is_multiple_of(4) && n <= 128 && k >= 256 => RocmGemvKind::F32Narrow,
        "f32" if k.is_multiple_of(4) => RocmGemvKind::F32,
        "f32" => return Some(Err(format!("k={k} is not a multiple of 4 for f32"))),
        "int4_g32" if k.is_multiple_of(32) => RocmGemvKind::Int4,
        "int4_g32" => return Some(Err(format!("k={k} is not a multiple of 32 for int4_g32"))),
        "q4_0" if k.is_multiple_of(32) => RocmGemvKind::Q4_0,
        "q4_0" => return Some(Err(format!("k={k} is not a multiple of 32 for q4_0"))),
        "mxfp8" if mode == 0 && k.is_multiple_of(32) => RocmGemvKind::Mxfp8,
        "mxfp8" if mode != 0 => return None,
        "mxfp8" => return Some(Err(format!("k={k} is not a multiple of 32 for mxfp8"))),
        other => {
            return Some(Err(format!(
                "weight form {other} (supports f32, bf16, int4_g32, q4_0, mxfp8)"
            )));
        }
    };
    let kernel = RocmGemv {
        n,
        k,
        mode,
        a,
        b,
        kind,
        form,
    };
    let mut reads = vec![x, w];
    if let Some(o) = other {
        reads.push(o);
    }
    Some(Ok(vec![Draft::new(kernel, reads, n)]))
}

fn propose_gemv(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (mat, mode, a, b, other) = rocm_gemv_epi(tree, at)?;
    check_gemv(tree, mat, mode, a, b, other)?.ok()
}

fn why_gemv(tree: &Tree, at: T) -> Option<String> {
    check_gemv(tree, at, 0, 1.0, 1.0, None)?.err()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RocmMmForm {
    Bf16,
    F32,
    Int4,
    Q4_0,
    Mxfp8,
}

impl RocmMmForm {
    fn entry(self, bm: usize, bn: usize, split: bool) -> &'static str {
        match (self, bm, bn, split) {
            (RocmMmForm::Bf16, 16, _, false) => "rocm_mm_bf16_r16",
            (RocmMmForm::Bf16, 16, _, true) => "rocm_mm_bf16_r16_sk",
            (RocmMmForm::Bf16, 32, _, false) => "rocm_mm_bf16_r32",
            (RocmMmForm::Bf16, 32, _, true) => "rocm_mm_bf16_r32_sk",
            (RocmMmForm::Bf16, 64, 64, false) => "rocm_mm_bf16_r64",
            (RocmMmForm::Bf16, 64, 64, true) => "rocm_mm_bf16_r64_sk",
            (RocmMmForm::Bf16, 64, _, false) => "rocm_mm_bf16_r64x128",
            (RocmMmForm::Bf16, 64, _, true) => "rocm_mm_bf16_r64x128_sk",
            (RocmMmForm::Bf16, _, _, false) => "rocm_mm_bf16_r128",
            (RocmMmForm::Bf16, _, _, true) => "rocm_mm_bf16_r128_sk",
            (RocmMmForm::F32, _, _, false) => "rocm_mm_f32",
            (RocmMmForm::F32, _, _, true) => "rocm_mm_f32_sk",
            (RocmMmForm::Int4, 16, _, false) => "rocm_mm_int4_r16",
            (RocmMmForm::Int4, 16, _, true) => "rocm_mm_int4_r16_sk",
            (RocmMmForm::Int4, 32, _, false) => "rocm_mm_int4_r32",
            (RocmMmForm::Int4, 32, _, true) => "rocm_mm_int4_r32_sk",
            (RocmMmForm::Int4, 64, _, false) => "rocm_mm_int4_r64",
            (RocmMmForm::Int4, 64, _, true) => "rocm_mm_int4_r64_sk",
            (RocmMmForm::Int4, _, _, false) => "rocm_mm_int4_r128",
            (RocmMmForm::Int4, _, _, true) => "rocm_mm_int4_r128_sk",
            (RocmMmForm::Q4_0, 16, _, false) => "rocm_mm_q4_0_r16",
            (RocmMmForm::Q4_0, 16, _, true) => "rocm_mm_q4_0_r16_sk",
            (RocmMmForm::Q4_0, 32, _, false) => "rocm_mm_q4_0_r32",
            (RocmMmForm::Q4_0, 32, _, true) => "rocm_mm_q4_0_r32_sk",
            (RocmMmForm::Q4_0, 64, _, false) => "rocm_mm_q4_0_r64",
            (RocmMmForm::Q4_0, 64, _, true) => "rocm_mm_q4_0_r64_sk",
            (RocmMmForm::Q4_0, _, _, false) => "rocm_mm_q4_0_r128",
            (RocmMmForm::Q4_0, _, _, true) => "rocm_mm_q4_0_r128_sk",
            (RocmMmForm::Mxfp8, 16, _, false) => "rocm_mm_mxfp8_r16",
            (RocmMmForm::Mxfp8, 16, _, true) => "rocm_mm_mxfp8_r16_sk",
            (RocmMmForm::Mxfp8, 64, _, false) => "rocm_mm_mxfp8_r64",
            (RocmMmForm::Mxfp8, 64, _, true) => "rocm_mm_mxfp8_r64_sk",
            (RocmMmForm::Mxfp8, _, _, false) => "rocm_mm_mxfp8_r128",
            (RocmMmForm::Mxfp8, _, _, true) => "rocm_mm_mxfp8_r128_sk",
        }
    }

    fn name(self, split: bool) -> &'static str {
        match (self, split) {
            (RocmMmForm::Bf16, false) => "rocm_mm_bf16",
            (RocmMmForm::Bf16, true) => "rocm_mm_bf16_sk",
            (RocmMmForm::F32, false) => "rocm_mm_f32",
            (RocmMmForm::F32, true) => "rocm_mm_f32_sk",
            (RocmMmForm::Int4, false) => "rocm_mm_int4_g32",
            (RocmMmForm::Int4, true) => "rocm_mm_int4_g32_sk",
            (RocmMmForm::Q4_0, false) => "rocm_mm_q4_0",
            (RocmMmForm::Q4_0, true) => "rocm_mm_q4_0_sk",
            (RocmMmForm::Mxfp8, false) => "rocm_mm_mxfp8",
            (RocmMmForm::Mxfp8, true) => "rocm_mm_mxfp8_sk",
        }
    }

    fn smem(self, bm: usize, bn: usize) -> usize {
        match (self, bm, bn) {
            (RocmMmForm::Bf16, 16, _) => 20 * 1024,
            (RocmMmForm::Bf16, 32, _) => 24 * 1024,
            (RocmMmForm::Bf16, 64, 64) => 16 * 1024,
            (RocmMmForm::Bf16, 64, _) => 24 * 1024,
            (RocmMmForm::Bf16, _, _) => 32 * 1024,
            (RocmMmForm::F32, _, _) => 9 * 1024,
            (RocmMmForm::Int4 | RocmMmForm::Q4_0, 16, _) => 20 * 1024,
            (RocmMmForm::Int4 | RocmMmForm::Q4_0, 32, _) => 24 * 1024,
            (_, 16, _) => 10 * 1024,
            (_, 64, _) => 12 * 1024,
            (_, _, _) => 22 * 1024,
        }
    }
}

/// RDNA 3/3.5 WMMA GEMM and multi-row BF16 GEMV kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = mm_name(self.kind, self.m, self.n, self.k, self.ks > 1),
    sizes = [self.m, self.n, self.k],
    work = self.m * self.n * self.k,
    accepts = mm_accepts,
    emits = f32_only,
    needs = rocm_needs(
        mm_smem(self.kind, self.m, self.n, self.k),
        mm_threads(self.kind, self.m, self.n, self.k),
        !is_bf16_mv(self.kind, self.m, self.n, self.k) && !matches!(self.kind, RocmMmForm::F32),
    ),
    order = Order::PerConfig,
    source = Source::rocm(
        rocm_linear_source(),
        mm_entry(self.kind, self.m, self.n, self.k, self.ks > 1),
    ),
    launches = mm_launches,
    shape = Shape::grid(
        mm_grid(self.kind, self.m, self.n, self.k, self.ks),
        mm_threads(self.kind, self.m, self.n, self.k),
    ),
    load = mm_load,
    unproven,
)]
struct RocmMm {
    m: usize,
    n: usize,
    k: usize,
    ks: usize,
    mode: u32,
    kind: RocmMmForm,
    form: &'static dyn Stored,
}

fn is_bf16_mv(kind: RocmMmForm, m: usize, n: usize, k: usize) -> bool {
    matches!(kind, RocmMmForm::Bf16) && m <= 4 && !(m >= 4 && k >= 4096 && n >= 1024)
}

fn mm_entry(kind: RocmMmForm, m: usize, n: usize, k: usize, split: bool) -> &'static str {
    if !is_bf16_mv(kind, m, n, k) {
        let (bm, bn) = mm_tile(kind, m, n);
        return kind.entry(bm, bn, split);
    }
    match (m, split) {
        (2, false) => "rocm_mm_bf16_mv2",
        (2, true) => "rocm_mm_bf16_mv2_sk",
        (3, false) => "rocm_mm_bf16_mv3",
        (3, true) => "rocm_mm_bf16_mv3_sk",
        (_, false) => "rocm_mm_bf16_mv4",
        (_, true) => "rocm_mm_bf16_mv4_sk",
    }
}

fn mm_name(kind: RocmMmForm, m: usize, n: usize, k: usize, split: bool) -> &'static str {
    match (is_bf16_mv(kind, m, n, k), split) {
        (true, false) => "rocm_mm_bf16_mv",
        (true, true) => "rocm_mm_bf16_mv_sk",
        (false, _) => kind.name(split),
    }
}

fn mm_smem(kind: RocmMmForm, m: usize, n: usize, k: usize) -> usize {
    if is_bf16_mv(kind, m, n, k) {
        0
    } else {
        let (bm, bn) = mm_tile(kind, m, n);
        kind.smem(bm, bn)
    }
}

fn mm_tile(kind: RocmMmForm, m: usize, n: usize) -> (usize, usize) {
    if matches!(kind, RocmMmForm::F32) {
        return (32, 32);
    }
    if m <= 16 {
        (16, 64)
    } else if matches!(kind, RocmMmForm::Bf16 | RocmMmForm::Int4 | RocmMmForm::Q4_0) && m <= 32 {
        (32, 64)
    } else if matches!(kind, RocmMmForm::Bf16) {
        if m >= 1536 && n >= 3072 {
            (128, 128)
        } else if m > 64 && n >= 128 && m.div_ceil(64) * n.div_ceil(128) >= 32 {
            (64, 128)
        } else {
            (64, 64)
        }
    } else if !matches!(kind, RocmMmForm::Mxfp8)
        && m >= 128
        && n >= 128
        && m.div_ceil(128) * n.div_ceil(128) >= 32
    {
        (128, 128)
    } else {
        (64, 64)
    }
}

fn mm_bk(kind: RocmMmForm, bm: usize) -> usize {
    if matches!(kind, RocmMmForm::Bf16 | RocmMmForm::Int4 | RocmMmForm::Q4_0) && bm <= 32 {
        128
    } else if matches!(kind, RocmMmForm::Bf16) {
        64
    } else {
        32
    }
}

fn mm_threads(kind: RocmMmForm, m: usize, n: usize, k: usize) -> usize {
    if is_bf16_mv(kind, m, n, k) {
        64
    } else if mm_tile(kind, m, n).1 == 128 {
        THREADS
    } else {
        MM_THREADS
    }
}

const MV_BN: usize = 4;

fn mv_cols(n: usize) -> usize {
    if n > 8192 { MV_BN * 4 } else { MV_BN }
}

fn mm_grid(kind: RocmMmForm, m: usize, n: usize, k: usize, ks: usize) -> (usize, usize) {
    if is_bf16_mv(kind, m, n, k) {
        return (n.div_ceil(mv_cols(n)) * ks, 1);
    }
    let (bm, bn) = mm_tile(kind, m, n);
    (n.div_ceil(bn) * ks, m.div_ceil(bm))
}

fn mm_accepts(k: &RocmMm, input: usize, form: &dyn Stored) -> bool {
    if k.ks == 1 && input >= 2 {
        return epi_accepts(k.mode, input, 2, rocm_o_bf16(k.mode), form);
    }
    weight_x_accepts(input, false, k.form, form)
}

fn mm_load(k: &RocmMm, _: usize) -> Option<Load> {
    let (across, down) = mm_grid(k.kind, k.m, k.n, k.k, k.ks);
    let threads = mm_threads(k.kind, k.m, k.n, k.k);
    let mut reads = vec![k.form.bytes(k.n * k.k) as f64, (4 * k.m * k.k) as f64];
    if k.ks == 1 {
        push_epi_reads(&mut reads, k.mode, rocm_o_bf16(k.mode), k.m, k.n);
    }
    let step_k = if is_bf16_mv(k.kind, k.m, k.n, k.k) {
        256
    } else {
        mm_bk(k.kind, mm_tile(k.kind, k.m, k.n).0)
    };
    let mut load = Load {
        threads: across * down * threads,
        group: threads,
        trips: (k.k.div_ceil(step_k) as f64 / k.ks as f64).max(1.0),
        reads,
        written: (4 * k.ks * k.m * k.n) as f64,
        flight: 1024.0,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    Some(load)
}

fn mm_launches(k: &RocmMm, step: &Step) -> Vec<Launch> {
    let shape = k.shape().expect("a grid");
    let other = if k.ks == 1 && has_other(k.mode) {
        step.read(2)
    } else {
        step.read(0)
    };
    let bias = if k.ks == 1 && has_bias2(k.mode) {
        step.read(3)
    } else {
        step.read(0)
    };
    let args = vec![
        step.read(0),
        step.read(1),
        other,
        bias,
        step.out(),
        Arg::count(k.m),
        Arg::count(k.n),
        Arg::count(k.k),
        Arg::value(&k.mode),
        Arg::count(k.ks),
    ];
    vec![Launch { args, shape }]
}

struct RocmSite {
    x: T,
    w: T,
    m: usize,
    n: usize,
    k: usize,
    ks: usize,
    kind: RocmMmForm,
    form: &'static dyn Stored,
}

impl MmDims for RocmSite {
    fn dims(&self) -> (usize, usize) {
        (self.m, self.n)
    }
}

impl RocmSite {
    fn draft(self, mode: u32, other: Option<T>, bias2: Option<T>) -> Vec<Draft> {
        let mm = RocmMm {
            m: self.m,
            n: self.n,
            k: self.k,
            ks: self.ks,
            mode: if self.ks > 1 { 0 } else { mode },
            kind: self.kind,
            form: self.form,
        };
        mm_draft(
            mm,
            [self.m, self.n],
            [self.x, self.w],
            self.ks,
            mode,
            [other, bias2],
            Some(rocm_linear_source()),
        )
    }
}

fn rocm_mv_ks(_m: usize, n: usize, k: usize) -> usize {
    let k8 = k / 8;
    let base = n.div_ceil(MV_BN);
    if k8 < 128 || base >= 192 {
        return 1;
    }
    let cap = if base >= 64 { 4 } else { 12 }.min(k8 / 32);
    let want = 192usize.div_ceil(base).clamp(1, cap);
    pick_divisor(k8, want, cap)
}

fn rocm_mm_ks(kind: RocmMmForm, m: usize, n: usize, k: usize) -> usize {
    if is_bf16_mv(kind, m, n, k) {
        return rocm_mv_ks(m, n, k);
    }
    let (bm, bn) = mm_tile(kind, m, n);
    let bk = mm_bk(kind, bm);
    let chunks = k.div_ceil(bk);
    let base = n.div_ceil(bn) * m.div_ceil(bm);
    if bk == 128 {
        if matches!(kind, RocmMmForm::Int4 | RocmMmForm::Q4_0) {
            if chunks < 8 || base >= 128 {
                return 1;
            }
            let cap = 4.min(chunks / 2);
            let want = 160usize.div_ceil(base).clamp(1, cap);
            return pick_divisor(chunks, want, cap);
        }
        if base < 16 && chunks >= 8 {
            let cap = 8.min(chunks / 2);
            let want = 48usize.div_ceil(base).clamp(1, cap);
            return pick_divisor(chunks, want, cap);
        }
        if m <= 8 && base < 64 && chunks >= 32 {
            let cap = 4.min(chunks / 2);
            let want = 160usize.div_ceil(base).clamp(1, cap);
            return pick_divisor(chunks, want, cap);
        }
        return 1;
    }
    let min_chunks = if bk == 64 { 16 } else { 32 };
    if chunks < min_chunks || base >= 32 {
        return 1;
    }
    let div = if bk == 64 { 2 } else { 4 };
    let cap = if base >= 16 { 4 } else { 8 }.min(chunks / div);
    let want = 48usize.div_ceil(base).clamp(1, cap);
    pick_divisor(chunks, want, cap)
}

fn check_mm(tree: &Tree, mat: T) -> Option<Result<RocmSite, String>> {
    let MatmulBase {
        x,
        w,
        m,
        n,
        k,
        form,
        ..
    } = match check_mm_base(tree, mat, false)? {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };
    let kind = match form.name() {
        "bf16" if (m <= 32 && k.is_multiple_of(8)) || k.is_multiple_of(16) => RocmMmForm::Bf16,
        "bf16" if m <= 32 => return Some(Err(format!("k={k} is not a multiple of 8 for bf16"))),
        "bf16" => return Some(Err(format!("k={k} is not a multiple of 16 for bf16"))),
        "f32" if k.is_multiple_of(4) => RocmMmForm::F32,
        "f32" => return Some(Err(format!("k={k} is not a multiple of 4 for f32"))),
        "int4_g32" if k.is_multiple_of(32) => RocmMmForm::Int4,
        "int4_g32" => return Some(Err(format!("k={k} is not a multiple of 32 for int4_g32"))),
        "q4_0" if k.is_multiple_of(32) => RocmMmForm::Q4_0,
        "q4_0" => return Some(Err(format!("k={k} is not a multiple of 32 for q4_0"))),
        "mxfp8" if k.is_multiple_of(32) => RocmMmForm::Mxfp8,
        "mxfp8" => return Some(Err(format!("k={k} is not a multiple of 32 for mxfp8"))),
        other => {
            return Some(Err(format!(
                "weight form {other} (supports f32, bf16, int4_g32, q4_0, mxfp8)"
            )));
        }
    };
    let ks = rocm_mm_ks(kind, m, n, k);
    Some(Ok(RocmSite {
        x,
        w,
        m,
        n,
        k,
        ks,
        kind,
        form,
    }))
}

fn mm_site(tree: &Tree, mat: T) -> Option<RocmSite> {
    check_mm(tree, mat)?.ok()
}

pub(crate) fn propose_rocm_mm(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, epi) = match_epi_site(tree, at, mm_site)?;
    Some(site.draft(epi.mode, epi.other, epi.bias2))
}

fn why_mm(tree: &Tree, at: T) -> Option<String> {
    check_mm(tree, at)?.err()
}

rocm_rule!("rocm_gemv", propose_gemv, why = why_gemv);
rocm_rule!("rocm_mm", propose_rocm_mm, why = why_mm);
