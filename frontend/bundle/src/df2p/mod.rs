//! Native `DF2P` packed DFlash drafter offer (`dflash.q4_0.pack`).

use std::collections::HashMap;
use std::error::Error;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use tessera_checkpoint::{Error as CkptError, Offer, Slice, Stored};
use tessera_engine::Bf16;
use tessera_engine::block::Q4_0;
use tessera_engine::dflash::{Config, TargetSpec, default_layers};
use tessera_engine::keys::{Keys, Offered};
use tessera_engine::storage::Form;

const DF2P_MAGIC: &[u8; 4] = b"DF2P";
const DF2P_FILE: &str = "dflash.q4_0.pack";

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Df2pDtype {
    F32,
    Bf16,
    F16,
    Q4_0,
}

impl Df2pDtype {
    fn parse(s: &str) -> Option<Self> {
        match s {
            "f32" => Some(Self::F32),
            "bf16" => Some(Self::Bf16),
            "f16" => Some(Self::F16),
            "q4_0" => Some(Self::Q4_0),
            _ => None,
        }
    }

    fn stored(self) -> Stored {
        match self {
            Self::F32 => Stored::F32,
            Self::Bf16 => Stored::BF16,
            Self::F16 => Stored::F16,
            Self::Q4_0 => Stored::Form(&Q4_0),
        }
    }

    fn row_bytes(self, cols: usize) -> usize {
        match self {
            Self::F32 => cols * 4,
            Self::Bf16 | Self::F16 => cols * 2,
            Self::Q4_0 => (cols / 32) * 18,
        }
    }
}

#[derive(Clone, Debug)]
struct Entry {
    dtype: Df2pDtype,
    rows: usize,
    cols: usize,
    offset: u64,
    bytes: usize,
}

/// Single-file `DF2P` drafter weight offer.
pub(crate) struct Df2pOffer {
    path: PathBuf,
    data_base: u64,
    slices: Vec<Slice>,
    entries: HashMap<String, Entry>,
}

fn has_df2p_magic(path: &Path) -> Result<bool> {
    let mut f = File::open(path)?;
    let mut buf = [0u8; 4];
    let n = f.read(&mut buf)?;
    Ok(n == 4 && &buf == DF2P_MAGIC)
}

/// Opens a `DF2P` pack from a file or directory.
pub(crate) fn open_df2p(path: &Path) -> Result<Option<Df2pOffer>> {
    if path.is_file() {
        return match has_df2p_magic(path)? {
            true => Ok(Some(Df2pOffer::open(path)?)),
            false => Ok(None),
        };
    }
    for rel in [DF2P_FILE, "drafter/dflash.q4_0.pack"] {
        let cand = path.join(rel);
        if cand.is_file() && has_df2p_magic(&cand)? {
            return Ok(Some(Df2pOffer::open(&cand)?));
        }
    }
    Ok(None)
}

fn infer_mask_token(target_dir: &Path, vocab: u64) -> u64 {
    let fallback = vocab.saturating_sub(1);
    let Ok(text) = std::fs::read_to_string(target_dir.join("tokenizer_config.json")) else {
        return fallback;
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&text) else {
        return fallback;
    };
    let Some(map) = val.get("added_tokens_decoder").and_then(|v| v.as_object()) else {
        return fallback;
    };
    let max_id = map.keys().filter_map(|k| k.parse::<u64>().ok()).max();
    match max_id {
        Some(id) if id + 1 < vocab => id + 1,
        _ => fallback,
    }
}

impl Df2pOffer {
    pub(crate) fn open(path: &Path) -> Result<Self> {
        let mut f = File::open(path)?;
        let mut prefix = [0u8; 12];
        f.read_exact(&mut prefix)?;
        if &prefix[0..4] != DF2P_MAGIC {
            return Err(format!("{}: not a DF2P file", path.display()).into());
        }
        let ver = u32::from_le_bytes(prefix[4..8].try_into().unwrap());
        if ver != 1 {
            return Err(format!("{}: unsupported DF2P version {ver}", path.display()).into());
        }
        let hlen = u32::from_le_bytes(prefix[8..12].try_into().unwrap()) as usize;
        let mut hbuf = vec![0u8; hlen];
        f.read_exact(&mut hbuf)?;
        let header = std::str::from_utf8(&hbuf)?;
        let data_base = 12u64 + hlen as u64;

        let mut slices = Vec::new();
        let mut entries = HashMap::new();
        for line in header.lines() {
            let line = line.trim();
            if line.is_empty() || line == "end" {
                continue;
            }
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.first() != Some(&"t") || parts.len() != 7 {
                return Err(format!("{}: malformed DF2P line `{line}`", path.display()).into());
            }
            let name = parts[1].to_string();
            let dtype = Df2pDtype::parse(parts[2])
                .ok_or_else(|| format!("{}: unsupported dtype `{}`", path.display(), parts[2]))?;
            let rows: usize = parts[3].parse()?;
            let cols: usize = parts[4].parse()?;
            let offset: u64 = parts[5].parse()?;
            let bytes: usize = parts[6].parse()?;
            let shape = if name.ends_with(".base_kernel")
                && rows >= 2
                && rows.is_multiple_of(2)
                && cols > 1
            {
                vec![2, rows / 2, cols]
            } else if cols == 1 {
                vec![rows]
            } else {
                vec![rows, cols]
            };
            slices.push(Slice {
                name: name.clone(),
                shape,
                stored: dtype.stored(),
            });
            entries.insert(
                name,
                Entry {
                    dtype,
                    rows,
                    cols,
                    offset,
                    bytes,
                },
            );
        }
        Ok(Self {
            path: path.to_path_buf(),
            data_base,
            slices,
            entries,
        })
    }

    fn read_bytes(&self, rel: u64, len: usize) -> std::result::Result<Vec<u8>, CkptError> {
        let mut f = File::open(&self.path)?;
        f.seek(SeekFrom::Start(self.data_base + rel))?;
        let mut buf = vec![0u8; len];
        f.read_exact(&mut buf)?;
        Ok(buf)
    }

    fn entry(&self, name: &str) -> std::result::Result<&Entry, CkptError> {
        self.entries
            .get(name)
            .ok_or_else(|| CkptError::Missing(name.to_string()))
    }

    pub(crate) fn config_json(
        &self,
        target_dir: &Path,
        target: &TargetSpec,
        has_embed_norm: bool,
    ) -> Result<serde_json::Value> {
        let shape_of = |name: &str| -> Result<(usize, usize)> {
            let e = self
                .entries
                .get(name)
                .ok_or_else(|| format!("DF2P pack missing {name}"))?;
            Ok((e.rows, e.cols))
        };
        let hidden = shape_of("norm.weight")?.0 as u64;
        let mut layers = 0u64;
        while self
            .entries
            .contains_key(&format!("layers.{layers}.input_layernorm.weight"))
        {
            layers += 1;
        }
        if layers == 0 {
            return Err("DF2P pack has no drafter layers".into());
        }
        let head_dim = shape_of("layers.0.self_attn.q_norm.weight")?.0 as u64;
        let heads = shape_of("layers.0.self_attn.q_proj.weight")?.0 as u64 / head_dim;
        let kv_heads = shape_of("layers.0.self_attn.k_proj.weight")?.0 as u64 / head_dim;
        let ffn = shape_of("layers.0.mlp.gate_proj.weight")?.0 as u64;
        let fc_cols = shape_of("fc.weight")?.1 as u64;
        let num_taps = (fc_cols / hidden).max(1);
        let target_layer_ids = default_layers(target.layers, num_taps);
        let num_target_layers = target_layer_ids
            .iter()
            .copied()
            .max()
            .unwrap_or(target.layers)
            .max(target.layers);
        let conv_taps = (shape_of("layers.0.attention_conv.base_kernel")?.0 / 2).max(1) as u64;
        let conv_rows = shape_of("layers.0.attention_conv.kernel_projection.weight")?.0 as u64;
        let conv_group_size = hidden / (conv_rows / (2 * conv_taps));
        let sel_rank = shape_of("candidate_selector.hidden_projection.weight")?.0 as u64;
        let valid_vocab = shape_of("candidate_selector.predecessor_codebook")?.0 as u64;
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
                "mask_token_id": infer_mask_token(target_dir, target.vocab),
                "target_layer_ids": target_layer_ids,
                "conv_kernel_size": conv_taps,
                "conv_group_size": conv_group_size,
                "selector_rank": sel_rank,
                "selector_top_k": 16,
                "valid_vocab": valid_vocab,
                "embed_norm": has_embed_norm,
                "quant": "int4_head",
            }
        }))
    }

    pub(crate) fn config(
        &self,
        target_dir: &Path,
        target: &TargetSpec,
        has_embed_norm: bool,
        [slots, context]: [u64; 2],
    ) -> Result<Config> {
        let json = self.config_json(target_dir, target, has_embed_norm)?;
        let offered = Offered::value(DF2P_FILE, json);
        let mut keys = Keys::new(std::slice::from_ref(&offered));
        let cfg = Config::read(&mut keys, target, slots, context);
        keys.finish()?;
        Ok(cfg)
    }
}

impl Offer for Df2pOffer {
    fn slices(&self) -> Vec<Slice> {
        self.slices.clone()
    }

    fn floats(&self, name: &str) -> std::result::Result<Vec<f32>, CkptError> {
        let e = self.entry(name)?;
        let raw = self.read_bytes(e.offset, e.bytes)?;
        let vals: Vec<f32> = match e.dtype {
            Df2pDtype::F32 => raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect(),
            Df2pDtype::Bf16 => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| Bf16(u16::from_le_bytes(*b)).to_f32())
                .collect(),
            Df2pDtype::F16 => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| tessera_engine::F16(u16::from_le_bytes(*b)).to_f32())
                .collect(),
            Df2pDtype::Q4_0 => Q4_0.unpack_all(&raw),
        };
        Ok(vals)
    }

    fn packed(&self, name: &str) -> std::result::Result<Vec<u8>, CkptError> {
        let e = self.entry(name)?;
        self.read_bytes(e.offset, e.bytes)
    }

    fn packed_rows(
        &self,
        name: &str,
        (r0, rcnt): (usize, usize),
    ) -> std::result::Result<Vec<u8>, CkptError> {
        let e = self.entry(name)?;
        if r0 + rcnt > e.rows {
            return Err(CkptError::Format(format!(
                "{name}: row range {r0}..{} past {}",
                r0 + rcnt,
                e.rows
            )));
        }
        let rb = e.dtype.row_bytes(e.cols);
        self.read_bytes(e.offset + (r0 * rb) as u64, rcnt * rb)
    }

    fn packed_share(
        &self,
        name: &str,
        rows: (usize, usize),
    ) -> std::result::Result<Vec<u8>, CkptError> {
        self.packed_rows(name, rows)
    }

    fn packed_axis(
        &self,
        name: &str,
        axis: u32,
        (start, count): (usize, usize),
    ) -> std::result::Result<Vec<u8>, CkptError> {
        let e = self.entry(name)?;
        if axis == 0 {
            return self.packed_rows(name, (start, count));
        }
        if axis != 1 {
            return self.packed(name);
        }
        let (off_b, len_b, rb) = match e.dtype {
            Df2pDtype::Q4_0 => (
                (start / 32) * 18,
                (count / 32) * 18,
                e.dtype.row_bytes(e.cols),
            ),
            _ => {
                let eb = e.dtype.row_bytes(1);
                (start * eb, count * eb, e.dtype.row_bytes(e.cols))
            }
        };
        let raw = self.read_bytes(e.offset, e.bytes)?;
        let mut out = Vec::with_capacity(e.rows * len_b);
        for r in 0..e.rows {
            let base = r * rb + off_b;
            out.extend_from_slice(&raw[base..base + len_b]);
        }
        Ok(out)
    }

    fn origin(&self) -> Option<String> {
        Some(self.path.display().to_string())
    }
}

#[cfg(test)]
mod df2p_test;
