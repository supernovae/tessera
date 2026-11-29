//! DFlash speculative bundle: tapped target plus cached drafter.

use crate::names::Rule;
use crate::repack::{self, Repack};
use crate::{Bundle, Overrides, Stream, Weights, load_tapped, offer};
use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::path::Path;
use tessera_checkpoint::{File, Offer, Slice, Stored, exlr8};
use tessera_engine::Bf16;
use tessera_engine::block::{INT4_G32, Q8_0};
use tessera_engine::dflash::{Config, DraftQuant, TargetSpec, stepper, stepper_rotated};
use tessera_engine::hf::{HIDDEN, LAYERS, TIED, VOCAB};
use tessera_engine::keys::{At, Keys, Offered};
use tessera_engine::{Graph, Norm, PathSeg, Pins, Steps, Weight};

const MELDED_FORMAT: &str = "gr8-ink2-dflash2-melded-v1";
const MELDED_FILE: &str = "dflash2-melded.safetensors";

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

/// Streamed drafter weights, cut per rank on load.
pub(crate) struct DraftWeights {
    graph: Graph,
    draft: Box<dyn Offer>,
    target: Box<dyn Offer>,
    rules: Vec<Rule>,
    pins: Pins,
}

impl Stream for DraftWeights {
    fn stream(
        &self,
        shares: &dyn Fn(u32) -> Option<tessera_engine::WeightShare>,
        take: &mut dyn FnMut(u32, Weight) -> Result<()>,
    ) -> Result<()> {
        let combined = Overlay::new(self.draft.as_ref(), self.target.as_ref());
        repack::stream(
            &self.graph,
            &combined,
            &self.rules,
            &self.pins,
            shares,
            take,
        )
    }
}

fn keep_bf16(path: &[PathSeg], quant: DraftQuant) -> bool {
    if matches!(
        path.last(),
        Some(PathSeg::Field(f)) if f == "embed" || f.ends_with("codebook")
    ) {
        return true;
    }
    if quant == DraftQuant::MxFp8 {
        return matches!(
            path.first(),
            Some(PathSeg::Field(f))
                if f == "fc" || f == "candidate_selector" || f == "tiered_head"
        );
    }
    false
}

/// Pins eligible float draft weights to MXFP8 or INT4 head.
pub(crate) fn draft_pins(
    graph: &Graph,
    offer: &dyn Offer,
    layers: u64,
    rules: &[&[Rule]],
    quant: DraftQuant,
) -> Result<Pins> {
    let mx = [Repack::mxfp8()];
    let head = [Repack::int4_g32(), Repack::mxfp8()];
    repack::pins(graph, offer, layers, rules, |path, dims| {
        if quant == DraftQuant::Bf16 || keep_bf16(path, quant) {
            return None;
        }
        let is_head = matches!(path, [PathSeg::Field(f)] if f == "head");
        let list: &[Option<Repack>] = if is_head { &head } else { &mx };
        Repack::first_fit(list, dims)
    })
}

/// Loaded target bundle paired with its DFlash drafter.
pub struct DFlash {
    pub target: Bundle,
    pub graph: Graph,
    pub weights: Weights,
    pub pins: Pins,
    pub block: usize,
    pub context: usize,
    pub mask_token: u32,
    pub causal: bool,
    /// 0-based target layer indices from the drafter config.
    pub target_layers: Vec<u64>,
}

/// Drafter slices supplemented by target embed and output head.
pub(crate) struct Overlay<'a> {
    primary: &'a dyn Offer,
    fallback: &'a dyn Offer,
    slices: Vec<Slice>,
    primary_names: HashSet<String>,
    /// Virtual 2D layer slices carved from 3D stacked bridge weights.
    stacked: HashMap<String, (String, usize, usize)>,
}

fn is_stacked_bridge(s: &Slice) -> bool {
    s.shape.len() == 3
        && (s.name.ends_with("early_read_weights") || s.name.ends_with("feature_write_weights"))
}

impl<'a> Overlay<'a> {
    pub fn new(primary: &'a dyn Offer, fallback: &'a dyn Offer) -> Self {
        let primary_slices = primary.slices();
        let mut slices = Vec::with_capacity(primary_slices.len() + 3);
        let mut primary_names = HashSet::with_capacity(primary_slices.len());
        let mut stacked = HashMap::new();
        let (mut has_embed, mut has_head, mut has_embed_norm) = (false, false, false);
        for s in primary_slices {
            primary_names.insert(s.name.clone());
            if is_stacked_bridge(&s) {
                let count = s.shape[0];
                let shape = vec![s.shape[1], s.shape[2]];
                for i in 0..count {
                    let vname = format!("{}.{i}", s.name);
                    stacked.insert(vname.clone(), (s.name.clone(), i, count));
                    slices.push(Slice {
                        name: vname,
                        shape: shape.clone(),
                        stored: s.stored,
                    });
                }
            } else {
                has_embed = has_embed || is_embed(&s.name);
                has_head = has_head || is_head(&s.name);
                has_embed_norm = has_embed_norm || is_embed_norm(&s.name);
                slices.push(s);
            }
        }
        if !has_embed || !has_head || !has_embed_norm {
            for s in fallback.slices() {
                let take = (!has_embed && is_embed(&s.name))
                    || (!has_head && is_head(&s.name))
                    || (!has_embed_norm && is_embed_norm(&s.name));
                if take && !primary_names.contains(&s.name) {
                    slices.push(s);
                }
            }
        }
        Self {
            primary,
            fallback,
            slices,
            primary_names,
            stacked,
        }
    }

    fn source(&self, name: &str) -> &'a dyn Offer {
        match self.primary_names.contains(name) {
            true => self.primary,
            false => self.fallback,
        }
    }
}

fn take_part<T: Copy>(data: &[T], index: usize, count: usize) -> Vec<T> {
    let chunk = data.len() / count;
    data[index * chunk..(index + 1) * chunk].to_vec()
}

impl Offer for Overlay<'_> {
    fn slices(&self) -> Vec<Slice> {
        self.slices.clone()
    }

    fn floats(&self, name: &str) -> std::result::Result<Vec<f32>, tessera_checkpoint::Error> {
        if let Some((parent, i, count)) = self.stacked.get(name) {
            let all = self.primary.floats(parent)?;
            return Ok(take_part(&all, *i, *count));
        }
        self.source(name).floats(name)
    }

    fn packed(&self, name: &str) -> std::result::Result<Vec<u8>, tessera_checkpoint::Error> {
        if let Some((parent, i, count)) = self.stacked.get(name) {
            let all = self.primary.packed(parent)?;
            return Ok(take_part(&all, *i, *count));
        }
        self.source(name).packed(name)
    }

    fn packed_rows(
        &self,
        name: &str,
        rows: (usize, usize),
    ) -> std::result::Result<Vec<u8>, tessera_checkpoint::Error> {
        self.source(name).packed_rows(name, rows)
    }

    fn packed_share(
        &self,
        name: &str,
        rows: (usize, usize),
    ) -> std::result::Result<Vec<u8>, tessera_checkpoint::Error> {
        self.source(name).packed_share(name, rows)
    }

    fn packed_axis(
        &self,
        name: &str,
        axis: u32,
        range: (usize, usize),
    ) -> std::result::Result<Vec<u8>, tessera_checkpoint::Error> {
        if self.stacked.contains_key(name) {
            return self.packed(name);
        }
        self.source(name).packed_axis(name, axis, range)
    }

    fn packed_axes(
        &self,
        name: &str,
        axis0: (usize, usize),
        inner: (u32, usize, usize),
    ) -> std::result::Result<Vec<u8>, tessera_checkpoint::Error> {
        if self.stacked.contains_key(name) {
            return self.packed(name);
        }
        self.source(name).packed_axes(name, axis0, inner)
    }

    fn origin(&self) -> Option<String> {
        match (self.primary.origin(), self.fallback.origin()) {
            (Some(a), Some(b)) => Some(format!("{a}, {b}")),
            (a, b) => a.or(b),
        }
    }

    fn notes(&self) -> Vec<String> {
        let mut out = self.primary.notes();
        out.extend(self.fallback.notes());
        out
    }
}

fn has_index(name: &str) -> bool {
    name.split(['.', '_', '-'])
        .any(|p| p.parse::<usize>().is_ok())
}

fn is_embed_norm(name: &str) -> bool {
    let stem = name.strip_suffix(".weight").unwrap_or(name);
    (stem == "embed_norm" || stem.ends_with(".embed_norm")) && !has_index(name)
}

fn is_head(name: &str) -> bool {
    let stem = name.strip_suffix(".weight").unwrap_or(name);
    (name.contains("lm_head")
        || name.starts_with("output.")
        || stem == "unembed"
        || stem.ends_with(".unembed"))
        && !has_index(name)
}

fn is_embed(name: &str) -> bool {
    !is_head(name)
        && !is_embed_norm(name)
        && !name.contains("visual")
        && !name.contains("vision")
        && (name.contains("embed") || name.contains("embd") || name.contains("wte"))
        && !has_index(name)
        && !name.contains("norm")
}

/// Weight-name rules for target-shared embed, head, and embed_norm slices.
pub(crate) fn shared_rules(slices: &[Slice]) -> Vec<Rule> {
    let mut rules = Vec::new();
    let (mut embed, mut head, mut enorm) = (false, false, false);
    for s in slices {
        let stem = s.name.strip_suffix(".weight").unwrap_or(&s.name);
        if !head && is_head(&s.name) && (stem == "unembed" || stem.ends_with(".unembed")) {
            rules.push(("head".into(), stem.into()));
            head = true;
        } else if !embed && is_embed(&s.name) && stem.ends_with(".embed") {
            rules.push(("embed".into(), stem.into()));
            embed = true;
        } else if !enorm && is_embed_norm(&s.name) {
            rules.push(("embed_norm".into(), stem.into()));
            enorm = true;
        }
    }
    rules
}

/// Whether the drafter checkpoint carries per-head Q/K norms.
pub(crate) fn has_norms(slices: &[Slice]) -> bool {
    slices
        .iter()
        .any(|s| s.name.contains("q_norm") || s.name.contains("q.norm"))
}

/// Reads the target's shared dimensions from `dir/config.json`.
fn target_spec(dir: &Path, overrides: &Overrides) -> Result<TargetSpec> {
    let at = At::top_or_text();
    overrides.config(dir, |k| TargetSpec {
        vocab: k.read(&at, VOCAB),
        hidden: k.read(&at, HIDDEN),
        layers: k.read(&at, LAYERS),
        tied: k.read_or(&at, TIED, false),
    })
}

/// Weight-name rules for DFlash2 convolutions and candidate selector.
pub(crate) fn extra_rules(config: &Config, slices: &[Slice]) -> Vec<Rule> {
    let prefix = match slices.iter().any(|s| s.name.starts_with("model.")) {
        true => "model.",
        false => "",
    };
    let mut rules = Vec::new();
    if config.conv.is_some() {
        for kind in ["attention_conv", "mlp_conv"] {
            for leaf in ["base_kernel", "kernel_projection"] {
                rules.push((
                    format!("layers.*.{kind}.{leaf}"),
                    format!("{prefix}layers.*.{kind}.{leaf}"),
                ));
            }
        }
    }
    if let Some(sel) = config.selector {
        rules.push((
            "candidate_selector.hidden_projection".into(),
            format!("{prefix}candidate_selector.hidden_projection"),
        ));
        if sel.svd_rank.is_some() {
            for leaf in ["pred_u", "pred_v", "succ_u", "succ_v"] {
                rules.push((
                    format!("candidate_selector.{leaf}"),
                    format!("{prefix}candidate_selector.{leaf}"),
                ));
            }
        } else {
            for leaf in ["predecessor_codebook", "successor_codebook"] {
                rules.push((
                    format!("candidate_selector.{leaf}"),
                    format!("{prefix}candidate_selector.{leaf}"),
                ));
            }
        }
    }
    if config.tiered_head.is_some() {
        for leaf in ["proj", "hi", "lo"] {
            rules.push((
                format!("tiered_head.{leaf}"),
                format!("{prefix}tiered_head.{leaf}"),
            ));
        }
    }
    if config.bridge.is_some() {
        let tencent = slices
            .iter()
            .any(|s| s.name.contains("selected_prefix_bridge."));
        if tencent {
            let b = format!("{prefix}selected_prefix_bridge");
            rules.push(("bridge.codebook".into(), format!("{b}.codebook")));
            rules.push(("bridge.gate".into(), format!("{b}.gate")));
            rules.push(("bridge.gate_bias".into(), format!("{b}.gate.bias")));
            rules.push(("bridge.pred_gate".into(), format!("{b}.predecessor_gate")));
            rules.push(("bridge.prev".into(), format!("{b}.prev")));
            let last = config.stack.layers.saturating_sub(1);
            for i in 0..last {
                rules.push((
                    format!("layers.{i}.bridge_read"),
                    format!("{b}.early_read_weights.{i}"),
                ));
            }
            rules.push((
                format!("layers.{last}.bridge_read"),
                format!("{b}.read_weight"),
            ));
            rules.push((
                "layers.*.bridge_write".into(),
                format!("{b}.feature_write_weights.*"),
            ));
        } else {
            rules.push(("bridge.codebook".into(), format!("{prefix}transfer_codes")));
            rules.push((
                "bridge.gate".into(),
                format!("{prefix}injection.receiver_gate"),
            ));
            rules.push(("bridge.gate_bias".into(), format!("{prefix}injection.bias")));
            rules.push((
                "bridge.pred_gate".into(),
                format!("{prefix}injection.predecessor_gate"),
            ));
            rules.push(("bridge.prev".into(), format!("{prefix}injection.message")));
            rules.push((
                "layers.*.bridge_read".into(),
                format!("{prefix}injection.readouts.*"),
            ));
            rules.push((
                "layers.*.bridge_write".into(),
                format!("{prefix}injection.writes.*"),
            ));
        }
    }
    rules
}

#[derive(Clone, Copy)]
enum MeldedKind {
    /// SoA split-half Q4_0 repacked into `INT4_G32`.
    Q4Int4,
    /// SoA Q8_0 repacked into `Q8_0`.
    Q8,
    /// SoA split-half Q4_0 decoded to `BF16`.
    Q4Bf16,
    /// SoA Q8_0 decoded to `BF16`.
    Q8Bf16,
}

impl MeldedKind {
    fn in_blk_bytes(self) -> usize {
        match self {
            Self::Q4Int4 | Self::Q4Bf16 => 16,
            Self::Q8 | Self::Q8Bf16 => 32,
        }
    }

    fn dst_blk_bytes(self) -> usize {
        match self {
            Self::Q4Int4 => 18,
            Self::Q8 => 34,
            Self::Q4Bf16 | Self::Q8Bf16 => 64,
        }
    }

    fn stored(self) -> Stored {
        match self {
            Self::Q4Int4 => Stored::Form(&INT4_G32),
            Self::Q8 => Stored::Form(&Q8_0),
            Self::Q4Bf16 | Self::Q8Bf16 => Stored::BF16,
        }
    }

    fn suffix(self) -> &'static str {
        match self {
            Self::Q4Int4 | Self::Q4Bf16 => ".qs",
            Self::Q8 | Self::Q8Bf16 => ".q8",
        }
    }
}

#[derive(Clone)]
struct MeldedEntry {
    kind: MeldedKind,
    rows: usize,
    cols: usize,
}

/// Single-file `gr8-ink2-dflash2-melded-v1` offer with `INT4_G32` repacking.
pub(crate) struct MeldedOffer {
    file: File,
    slices: Vec<Slice>,
    quant: HashMap<String, MeldedEntry>,
}

/// Repacks one SoA split-half Q4_0 block into `INT4_G32`.
#[inline(always)]
pub(crate) fn repack_q4_block(p: &[u8], sc: [u8; 2], dst: &mut [u8]) {
    dst[0] = sc[0];
    dst[1] = sc[1];
    for i in 0..8 {
        let (a, b) = (p[2 * i], p[2 * i + 1]);
        dst[2 + i] = (a & 0x0F) | ((b & 0x0F) << 4);
        dst[10 + i] = (a >> 4) | (b & 0xF0);
    }
}

/// Decodes one SoA split-half Q4_0 block to 32 BF16 values.
#[inline(always)]
pub(crate) fn decode_q4_block_bf16(p: &[u8], sc: [u8; 2], dst: &mut [u8]) {
    let scale = repack::widen_f16(u16::from_le_bytes(sc));
    for i in 0..16 {
        let b = p[i];
        let lo = ((b & 0x0F) as i32 - 8) as f32 * scale;
        let hi = ((b >> 4) as i32 - 8) as f32 * scale;
        dst[2 * i..2 * i + 2].copy_from_slice(&Bf16::from(lo).0.to_le_bytes());
        dst[32 + 2 * i..34 + 2 * i].copy_from_slice(&Bf16::from(hi).0.to_le_bytes());
    }
}

/// Decodes one SoA Q8_0 block to 32 BF16 values.
#[inline(always)]
fn decode_q8_block_bf16(p: &[u8], sc: [u8; 2], dst: &mut [u8]) {
    let scale = repack::widen_f16(u16::from_le_bytes(sc));
    for i in 0..32 {
        let v = (p[i] as i8) as f32 * scale;
        dst[2 * i..2 * i + 2].copy_from_slice(&Bf16::from(v).0.to_le_bytes());
    }
}

/// Transforms `[rows, col_blks]` SoA blocks in parallel across threads.
fn transform_blocks(
    kind: MeldedKind,
    qs: &[u8],
    sc: &[u8],
    rows: usize,
    total_nb: usize,
    (b0, bcnt): (usize, usize),
) -> Vec<u8> {
    let (in_b, dst_b) = (kind.in_blk_bytes(), kind.dst_blk_bytes());
    let row_out = bcnt * dst_b;
    let mut out = vec![0u8; rows * row_out];
    let emit = |inp: &[u8], sc2: [u8; 2], dst: &mut [u8]| match kind {
        MeldedKind::Q4Int4 => repack_q4_block(inp, sc2, dst),
        MeldedKind::Q8 => {
            dst[0] = sc2[0];
            dst[1] = sc2[1];
            dst[2..34].copy_from_slice(inp);
        }
        MeldedKind::Q4Bf16 => decode_q4_block_bf16(inp, sc2, dst),
        MeldedKind::Q8Bf16 => decode_q8_block_bf16(inp, sc2, dst),
    };
    let run_chunk = |r_start: usize, dst_chunk: &mut [u8]| {
        for (ri, dst_row) in dst_chunk.chunks_exact_mut(row_out).enumerate() {
            let row_base = (r_start + ri) * total_nb + b0;
            for b in 0..bcnt {
                let sb = row_base + b;
                let sc2 = [sc[sb * 2], sc[sb * 2 + 1]];
                let inp = &qs[sb * in_b..(sb + 1) * in_b];
                emit(inp, sc2, &mut dst_row[b * dst_b..(b + 1) * dst_b]);
            }
        }
    };
    let threads = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min((rows * bcnt) / 4096);
    if threads <= 1 || rows < 2 {
        run_chunk(0, &mut out);
        return out;
    }
    let per = rows.div_ceil(threads);
    std::thread::scope(|scope| {
        for (ti, chunk) in out.chunks_mut(per * row_out).enumerate() {
            let r_start = ti * per;
            scope.spawn(move || run_chunk(r_start, chunk));
        }
    });
    out
}

impl MeldedOffer {
    pub(crate) fn new(file: File) -> Result<Self> {
        let raw = file.slices();
        let by_name: HashMap<&str, &Slice> = raw.iter().map(|s| (s.name.as_str(), s)).collect();
        let mut slices = Vec::with_capacity(raw.len());
        let mut quant = HashMap::new();
        for s in &raw {
            if s.name.ends_with(".sc") {
                continue;
            }
            let pair = if let Some(stem) = s.name.strip_suffix(".qs") {
                Some((stem, true))
            } else {
                s.name.strip_suffix(".q8").map(|stem| (stem, false))
            };
            let Some((stem, is_q4)) = pair else {
                slices.push(s.clone());
                continue;
            };
            let sc_name = format!("{stem}.sc");
            let sc = by_name
                .get(sc_name.as_str())
                .ok_or_else(|| format!("melded tensor {stem} missing {sc_name}"))?;
            if s.shape.len() != 2 || sc.shape.len() != 2 {
                return Err(format!("melded tensor {stem} must be 2D").into());
            }
            let (rows, cols) = (s.shape[0], if is_q4 { s.shape[1] * 2 } else { s.shape[1] });
            if !cols.is_multiple_of(32) || sc.shape != [rows, cols / 32] {
                return Err(format!("melded tensor {stem} has mismatched scale shape").into());
            }
            let cb = stem.ends_with("codebook");
            let kind = match (is_q4, cb) {
                (true, false) => MeldedKind::Q4Int4,
                (false, false) => MeldedKind::Q8,
                (true, true) => MeldedKind::Q4Bf16,
                (false, true) => MeldedKind::Q8Bf16,
            };
            slices.push(Slice {
                name: stem.into(),
                shape: vec![rows, cols],
                stored: kind.stored(),
            });
            quant.insert(stem.into(), MeldedEntry { kind, rows, cols });
        }
        Ok(Self {
            file,
            slices,
            quant,
        })
    }

    fn read_packed(
        &self,
        name: &str,
        (r0, rcnt): (usize, usize),
        col_range: Option<(usize, usize)>,
    ) -> std::result::Result<Vec<u8>, tessera_checkpoint::Error> {
        let Some(e) = self.quant.get(name) else {
            return match col_range {
                None if r0 == 0
                    && rcnt
                        == self
                            .file
                            .shape(name)
                            .and_then(|s| s.first())
                            .copied()
                            .unwrap_or(0) =>
                {
                    self.file.packed(name)
                }
                None => self.file.packed_rows(name, (r0, rcnt)),
                Some(_) => self.file.packed(name),
            };
        };
        if r0 + rcnt > e.rows {
            return Err(tessera_checkpoint::Error::Format(format!(
                "{name}: row range {r0}..{} past {}",
                r0 + rcnt,
                e.rows
            )));
        }
        let nb = e.cols / 32;
        let col_blks = match col_range {
            Some((c0, ccnt)) => {
                if !c0.is_multiple_of(32) || !ccnt.is_multiple_of(32) || c0 + ccnt > e.cols {
                    return Err(tessera_checkpoint::Error::Format(format!(
                        "{name}: column range {c0}..{} not 32-aligned",
                        c0 + ccnt
                    )));
                }
                (c0 / 32, ccnt / 32)
            }
            None => (0, nb),
        };
        let q_name = format!("{name}{}", e.kind.suffix());
        let sc_name = format!("{name}.sc");
        let q_stride = (nb * e.kind.in_blk_bytes()) as u64;
        let sc_stride = (nb * 2) as u64;
        let qs = self
            .file
            .bytes_at(&q_name, r0 as u64 * q_stride, Some(rcnt as u64 * q_stride))?;
        let sc = self.file.bytes_at(
            &sc_name,
            r0 as u64 * sc_stride,
            Some(rcnt as u64 * sc_stride),
        )?;
        Ok(transform_blocks(e.kind, &qs, &sc, rcnt, nb, col_blks))
    }
}

impl Offer for MeldedOffer {
    fn slices(&self) -> Vec<Slice> {
        self.slices.clone()
    }

    fn floats(&self, name: &str) -> std::result::Result<Vec<f32>, tessera_checkpoint::Error> {
        let Some(e) = self.quant.get(name) else {
            return self.file.floats(name);
        };
        let q_name = format!("{name}{}", e.kind.suffix());
        let sc_name = format!("{name}.sc");
        let (qs, sc) = (self.file.bytes(&q_name)?, self.file.bytes(&sc_name)?);
        let nb = e.cols / 32;
        let mut out = vec![0.0f32; e.rows * e.cols];
        for blk in 0..e.rows * nb {
            let scale = repack::widen_f16(u16::from_le_bytes([sc[blk * 2], sc[blk * 2 + 1]]));
            let dst = &mut out[blk * 32..(blk + 1) * 32];
            if e.kind.in_blk_bytes() == 16 {
                let p = &qs[blk * 16..(blk + 1) * 16];
                for i in 0..16 {
                    dst[i] = ((p[i] & 0x0F) as i32 - 8) as f32 * scale;
                    dst[16 + i] = ((p[i] >> 4) as i32 - 8) as f32 * scale;
                }
            } else {
                let p = &qs[blk * 32..(blk + 1) * 32];
                for i in 0..32 {
                    dst[i] = (p[i] as i8) as f32 * scale;
                }
            }
        }
        Ok(out)
    }

    fn packed(&self, name: &str) -> std::result::Result<Vec<u8>, tessera_checkpoint::Error> {
        match self.quant.get(name) {
            Some(e) => self.read_packed(name, (0, e.rows), None),
            None => self.file.packed(name),
        }
    }

    fn packed_rows(
        &self,
        name: &str,
        rows: (usize, usize),
    ) -> std::result::Result<Vec<u8>, tessera_checkpoint::Error> {
        self.read_packed(name, rows, None)
    }

    fn packed_share(
        &self,
        name: &str,
        rows: (usize, usize),
    ) -> std::result::Result<Vec<u8>, tessera_checkpoint::Error> {
        self.read_packed(name, rows, None)
    }

    fn packed_axis(
        &self,
        name: &str,
        axis: u32,
        range: (usize, usize),
    ) -> std::result::Result<Vec<u8>, tessera_checkpoint::Error> {
        match (axis, self.quant.get(name)) {
            (0, Some(_)) => self.read_packed(name, range, None),
            (1, Some(e)) => self.read_packed(name, (0, e.rows), Some(range)),
            (0, None) => self.file.packed_rows(name, range),
            _ => self.file.packed(name),
        }
    }

    fn origin(&self) -> Option<String> {
        self.file.origin()
    }
}

/// Opens a melded drafter from a file or folder.
pub(crate) fn open_melded(path: &Path) -> Result<Option<File>> {
    if path.is_file() {
        let file = File::open(path)?;
        if file.meta("format") != Some(MELDED_FORMAT) {
            return Err(format!("{}: unsupported drafter format", path.display()).into());
        }
        return Ok(Some(file));
    }
    let bundled = path.join(MELDED_FILE);
    if bundled.is_file() {
        let file = File::open(&bundled)?;
        if file.meta("format") == Some(MELDED_FORMAT) {
            return Ok(Some(file));
        }
    }
    Ok(None)
}

/// Synthesizes DFlash config JSON from a melded safetensors header.
pub(crate) fn melded_config_json(
    file: &File,
    target: &TargetSpec,
    has_embed_norm: bool,
) -> Result<serde_json::Value> {
    let shape_of = |name: &str| -> Result<&[usize]> {
        file.shape(name)
            .ok_or_else(|| format!("melded file missing {name}").into())
    };
    let mat_rows = |stem: &str| -> Result<u64> {
        for suffix in [".qs", ".q8", ""] {
            if let Some(sh) = file.shape(&format!("{stem}{suffix}")) {
                return Ok(sh[0] as u64);
            }
        }
        Err(format!("melded file missing {stem}").into())
    };
    let hidden = shape_of("norm.weight")?[0] as u64;
    let mut layers = 0u64;
    while file
        .shape(&format!("layers.{layers}.input_layernorm.weight"))
        .is_some()
    {
        layers += 1;
    }
    if layers == 0 {
        return Err("melded file has no drafter layers".into());
    }
    let head_dim = shape_of("layers.0.self_attn.q_norm.weight")?[0] as u64;
    let heads = mat_rows("layers.0.self_attn.q_proj.weight")? / head_dim;
    let kv_heads = mat_rows("layers.0.self_attn.k_proj.weight")? / head_dim;
    let ffn = mat_rows("layers.0.mlp.gate_proj.weight")?;
    let conv_taps = shape_of("layers.0.attention_conv.base_kernel")?[1] as u64;
    let conv_rows = mat_rows("layers.0.attention_conv.kernel_projection.weight")?;
    let conv_group_size = hidden / (conv_rows / (2 * conv_taps));
    let sel_rank = mat_rows("candidate_selector.hidden_projection.weight")?;
    let target_layer_ids: Vec<u64> = match file.meta("target_layer_ids") {
        Some(raw) => serde_json::from_str(raw)?,
        None => vec![5, 23, 41, 48],
    };
    let num_target_layers = target_layer_ids
        .iter()
        .copied()
        .max()
        .unwrap_or(target.layers)
        .max(target.layers);
    let valid_vocab: u64 = match file.meta("valid_vocab") {
        Some(raw) => raw.parse()?,
        None => mat_rows("candidate_selector.predecessor_codebook")?,
    };
    Ok(serde_json::json!({
        "vocab_size": target.vocab,
        "hidden_size": hidden,
        "num_hidden_layers": layers,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "intermediate_size": ffn,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "is_causal": false,
        "use_sliding_window": true,
        "sliding_window": 2048,
        "num_target_layers": num_target_layers,
        "block_size": 8,
        "dflash_config": {
            "block_size": 8,
            "mask_token_id": 200056,
            "target_layer_ids": target_layer_ids,
            "conv_kernel_size": conv_taps,
            "conv_group_size": conv_group_size,
            "selector_rank": sel_rank,
            "selector_top_k": 16,
            "final_logit_softcapping": 30.0,
            "selector_softcap_mode": "after_correction",
            "valid_vocab": valid_vocab,
            "embed_norm": has_embed_norm,
            "quant": "bf16",
        }
    }))
}

fn melded_config(
    file: &File,
    target: &TargetSpec,
    has_embed_norm: bool,
    [slots, context]: [u64; 2],
) -> Result<Config> {
    let json = melded_config_json(file, target, has_embed_norm)?;
    let offered = Offered::value(MELDED_FILE, json);
    let mut keys = Keys::new(std::slice::from_ref(&offered));
    let cfg = Config::read(&mut keys, target, slots, context);
    keys.finish()?;
    Ok(cfg)
}

/// Loads a tapped target model and its DFlash drafter.
pub fn load(
    [target_dir, draft_dir]: [&Path; 2],
    ([slots, context], steps): ([u64; 2], Steps),
    user: &[Rule],
    overrides: &Overrides,
    manifest: Option<&str>,
) -> Result<DFlash> {
    let spec = target_spec(target_dir, overrides)?;
    let melded = open_melded(draft_dir)?;
    let target_offer = offer(target_dir, manifest)?;
    let draft_over = overrides.under("draft");
    let mut config = match &melded {
        Some(file) => {
            let has_en = target_offer.slices().iter().any(|s| is_embed_norm(&s.name));
            melded_config(file, &spec, has_en, [slots, context])?
        }
        None => draft_over.config(draft_dir, |k| Config::read(k, &spec, slots, context))?,
    };
    let draft_ctx = draft_context(context, config.sliding_window);
    config.stack.max_context = draft_ctx;
    let tap_layers = config.tap_layers();
    let target = load_tapped(
        target_dir,
        [slots, context],
        user,
        steps,
        overrides,
        manifest,
        &tap_layers,
    )
    .map_err(|e| crate::names::context(e, "target", None))?;
    let (draft_exlr8, draft_offer): (bool, Box<dyn Offer>) = match melded {
        Some(file) => (false, Box::new(MeldedOffer::new(file)?)),
        None => (exlr8::is_release(draft_dir), offer(draft_dir, None)?),
    };
    let draft_slices = draft_offer.slices();
    let graph = match (draft_exlr8, has_norms(&draft_slices)) {
        (true, true) => stepper_rotated::<Norm>(&config),
        (true, false) => stepper_rotated::<()>(&config),
        (false, true) => stepper::<Norm>(&config),
        (false, false) => stepper::<()>(&config),
    };
    let combined = Overlay::new(draft_offer.as_ref(), target_offer.as_ref());
    let mut rules = extra_rules(&config, &draft_slices);
    rules.extend(shared_rules(&combined.slices()));
    rules.extend_from_slice(user);
    let draft_pins = draft_pins(
        &graph,
        &combined,
        config.stack.layers,
        &[&rules],
        config.quant,
    )
    .map_err(|e| crate::names::context(e, "DFlash drafter", None))?;
    drop(combined);
    let weights = Weights::Streamed(Box::new(DraftWeights {
        graph: graph.clone(),
        draft: draft_offer,
        target: target_offer,
        rules,
        pins: draft_pins.clone(),
    }));
    Ok(DFlash {
        target,
        graph,
        weights,
        pins: draft_pins,
        block: config.block_size as usize,
        context: draft_ctx as usize,
        mask_token: config.mask_token,
        causal: config.causal,
        target_layers: config.target_layers,
    })
}

/// Drafter KV capacity for sliding-window models.
pub(crate) fn draft_context(context: u64, sliding_window: Option<u64>) -> u64 {
    match sliding_window {
        Some(w) => context.min(w.saturating_add(32_768).next_power_of_two()),
        None => context,
    }
}
