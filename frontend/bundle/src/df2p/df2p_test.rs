use std::io::Write;

use tessera_checkpoint::{Offer, Stored};
use tessera_engine::block::Q4_0;
use tessera_engine::dflash::{DraftQuant, TargetSpec};
use tessera_engine::storage::Form;

use super::{Df2pOffer, open_df2p};

#[test]
fn df2p_open_and_config() {
    let dir = tessera_testkit::scratch("df2p-test");
    let _ = std::fs::remove_dir_all(&dir);
    let path = dir.join("drafter/dflash.q4_0.pack");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();

    let q4_row = Q4_0.pack(&[0.25f32; 64]);
    let q4_fc: Vec<u8> = (0..64).flat_map(|_| Q4_0.pack(&[0.1f32; 128])).collect();
    let q4_mat: Vec<u8> = (0..64).flat_map(|_| q4_row.clone()).collect();
    let f64: Vec<u8> = [1.0f32; 64]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let fbk: Vec<u8> = (0..256).flat_map(|i| (i as f32).to_le_bytes()).collect();
    let cb = vec![0u8; 200 * 32 * 2];

    let mut hdr = String::new();
    let mut pay = Vec::<u8>::new();
    let rows: [(&str, &str, usize, usize, &[u8]); 13] = [
        ("norm.weight", "f32", 64, 1, &f64),
        ("hidden_norm.weight", "f32", 64, 1, &f64),
        ("fc.weight", "q4_0", 64, 128, &q4_fc),
        ("layers.0.input_layernorm.weight", "f32", 64, 1, &f64),
        (
            "layers.0.self_attn.q_norm.weight",
            "f32",
            32,
            1,
            &f64[..128],
        ),
        (
            "layers.0.self_attn.k_norm.weight",
            "f32",
            32,
            1,
            &f64[..128],
        ),
        ("layers.0.self_attn.q_proj.weight", "q4_0", 64, 64, &q4_mat),
        ("layers.0.self_attn.k_proj.weight", "q4_0", 64, 64, &q4_mat),
        ("layers.0.mlp.gate_proj.weight", "q4_0", 64, 64, &q4_mat),
        ("layers.0.attention_conv.base_kernel", "f32", 4, 64, &fbk),
        (
            "layers.0.attention_conv.kernel_projection.weight",
            "q4_0",
            16,
            64,
            &q4_mat[..16 * 36],
        ),
        (
            "candidate_selector.hidden_projection.weight",
            "q4_0",
            32,
            64,
            &q4_mat[..32 * 36],
        ),
        (
            "candidate_selector.predecessor_codebook",
            "bf16",
            200,
            32,
            &cb,
        ),
    ];
    for (n, dt, r, c, d) in rows {
        hdr.push_str(&format!("t {n} {dt} {r} {c} {} {}\n", pay.len(), d.len()));
        pay.extend_from_slice(d);
    }
    hdr.push_str("end\n");

    let mut f = std::fs::File::create(&path).unwrap();
    let hlen = (hdr.len() as u32).to_le_bytes();
    for b in [
        &b"DF2P"[..],
        &1u32.to_le_bytes(),
        &hlen,
        hdr.as_bytes(),
        &pay,
    ] {
        f.write_all(b).unwrap();
    }

    let offer = open_df2p(&dir).unwrap().expect("auto discover");
    assert!(open_df2p(&path).unwrap().is_some());
    let fc = offer
        .slices()
        .into_iter()
        .find(|s| s.name == "fc.weight")
        .unwrap();
    assert_eq!((fc.shape, fc.stored), (vec![64, 128], Stored::Form(&Q4_0)));
    let bk = offer.floats("layers.0.attention_conv.base_kernel").unwrap();
    assert_eq!(bk.len(), 256);
    assert_eq!(offer.packed_rows("fc.weight", (2, 3)).unwrap().len(), 216);
    assert_eq!(
        offer.packed_axis("fc.weight", 1, (32, 64)).unwrap().len(),
        2304
    );

    std::fs::write(
        dir.join("tokenizer_config.json"),
        r#"{"added_tokens_decoder":{"248044":{},"248076":{}}}"#,
    )
    .unwrap();
    let tgt = TargetSpec {
        vocab: 248_320,
        hidden: 64,
        layers: 48,
        tied: false,
    };
    let cfg = offer.config(&dir, &tgt, false, [4, 2048]).unwrap();
    assert_eq!(
        (cfg.stack.layers, cfg.target_layers.len(), cfg.mask_token),
        (1, 2, 248_077)
    );
    assert_eq!(cfg.quant, DraftQuant::Int4Head);
    let _ = Df2pOffer::open(&path).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}
