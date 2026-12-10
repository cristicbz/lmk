//! Bits per byte of the on-device model (the real int4/int8 runtime, not fake-quant) on the
//! documents exported by `python -m lmkconv.bpb --export-docs <dir>/bpb_docs.json`: eval/corpus
//! and Tatoeba test sentences after the native header, normalised over the valid ids like the
//! Python reference. Compare with `results/bpb_gptq.json` (`gptq-g32`: the same weights in
//! fake-quant).
//!
//!   cargo run --release -p lmk-model --example bpb -- [--model-dir ../models/qwen3-asr-0.6b] [--keep en,ro]

use std::collections::BTreeMap;

use lmk_model::model::kept_ids;
use lmk_model::{LanguageModel, Qwen3Model};
use lmk_num::LossyFrom;
use serde_json::Value;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |k: &str| args.iter().position(|a| a == k).map(|i| args[i + 1].clone());
    let dir = arg("--model-dir").unwrap_or_else(|| "../models/qwen3-asr-0.6b".into());
    let bytes = std::fs::read(format!("{dir}/model.lmq4")).expect("model.lmq4");
    let mut m = Qwen3Model::from_bytes(&bytes, 8).expect("model");
    drop(bytes);
    if let Some(keep) = arg("--keep") {
        let maps: Vec<Vec<u8>> = std::iter::once("always")
            .chain(keep.split(','))
            .map(|n| std::fs::read(format!("{dir}/keep/{n}.bin")).expect("keep bitmap"))
            .collect();
        let refs: Vec<&[u8]> = maps.iter().map(Vec::as_slice).collect();
        let ids = kept_ids(&refs, 151_936);
        m.set_kept(Some(&ids));
    }
    let docs: Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{dir}/bpb_docs.json")).expect("bpb_docs.json")).unwrap();
    let (mut nll, mut nbytes) = (0f64, 0usize);
    let mut per: BTreeMap<String, (f64, usize)> = BTreeMap::new();
    let t = std::time::Instant::now();
    let mut ninf = 0;
    for d in docs["docs"].as_array().unwrap() {
        let ids = |k: &str| -> Vec<u32> {
            d[k].as_array().unwrap().iter().map(|x| u32::try_from(x.as_u64().unwrap()).unwrap()).collect()
        };
        let (header, body) = (ids("header"), ids("ids"));
        let base = m.prefill(&header, None);
        let (_, lp) = m.score(&body, Some(&base));
        let mut s = 0f64;
        for &x in &lp {
            if x.is_finite() {
                s -= f64::from(x);
            } else {
                ninf += 1;
                s += 30.0;
            }
        }
        let nb = usize::try_from(d["nbytes"].as_u64().unwrap()).unwrap();
        nll += s;
        nbytes += nb;
        let e = per.entry(d["lang"].as_str().unwrap().to_string()).or_default();
        e.0 += s;
        e.1 += nb;
    }
    let bpb = nll / std::f64::consts::LN_2 / f64::lossy_from(nbytes);
    println!(
        "bpb {bpb:.4} over {nbytes} bytes ({:.0} s, {ninf} targets outside the kept set, charged 30 nats)",
        t.elapsed().as_secs_f64()
    );
    for (l, (s, b)) in per {
        println!("  {l}: {:.4}", s / std::f64::consts::LN_2 / f64::lossy_from(b));
    }
}
