//! Single-thread decode-step timing with the per-phase profile (attention vs matmuls) at a
//! given context length, also as wasm32-wasip1 in Node's V8 (the browser's engine):
//!
//!   cargo run --release -p lmk-model --example attn_bench -- <model dir> [ctx] [segs] [steps] [ms] [full]
//!   RUSTFLAGS="-C target-feature=+simd128,+relaxed-simd" cargo build --release -p lmk-model \
//!       --no-default-features --example attn_bench --target wasm32-wasip1
//!   node tools/wasi-run.mjs target/wasm32-wasip1/release/examples/attn_bench.wasm <dir> 1024
//!
//! `segs`: the context as a chain of that many snapshot segments (the keyboard's per-word
//! prefills); the steps fork rows like a beam (M = 1, 8, 16). Last line: a 16-token prefill on
//! the context (a prewarm slice) with and without the head (`prefill_kv`).

use std::time::Instant;

use lmk_model::{LanguageModel, Qwen3Model, profile};
use lmk_num::LossyFrom;

fn clock() -> f64 {
    use std::sync::OnceLock;
    static T0: OnceLock<Instant> = OnceLock::new();
    T0.get_or_init(Instant::now).elapsed().as_secs_f64() * 1e3
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dir = &a[1];
    let ctx: usize = a.get(2).map_or(512, |x| x.parse().unwrap());
    let segs: usize = a.get(3).map_or(1, |x| x.parse().unwrap());
    let steps: usize = a.get(4).map_or(4, |x| x.parse().unwrap());
    let ms: Vec<usize> = a.get(5).map_or(vec![1, 8, 16], |x| x.split(',').map(|v| v.parse().unwrap()).collect());
    let full_head = a.get(6).is_some_and(|x| x == "full");
    let bytes = std::fs::read(format!("{dir}/model.lmq4")).expect("model.lmq4");
    let mut m = Qwen3Model::from_bytes(&bytes, 16).expect("model");
    drop(bytes);
    let keep = std::fs::read(format!("{dir}/keep/always.bin")).expect("keep");
    let en = std::fs::read(format!("{dir}/keep/en.bin")).expect("keep");
    let ids = lmk_model::model::kept_ids(&[&keep, &en], m.vocab_size());
    if !full_head {
        m.set_kept(Some(&ids));
    }
    let toks: Vec<u32> = (0..u32::try_from(ctx).unwrap()).map(|i| 1000 + (i * 7919) % 50000).collect();
    let per = ctx.div_ceil(segs.max(1));
    let mut snap = m.prefill(&toks[..per.min(ctx)], None);
    for c in toks[per.min(ctx)..].chunks(per) {
        snap = m.prefill(c, Some(&snap));
    }
    println!(
        "backend {} ctx {ctx} in {} segments, head {}",
        m.backend().name(),
        snap.segments(),
        if full_head { "full".to_string() } else { format!("{} kept (en)", ids.len()) }
    );
    for mrows in ms {
        m.begin(&snap);
        let _ = m.step(&[0], &[264]);
        let t: Vec<u32> = (0..u32::try_from(mrows).unwrap()).map(|i| 300 + i).collect();
        let _ = m.step(&vec![0; mrows], &t);
        let parents: Vec<usize> = (0..mrows).collect();
        profile::set_enabled(true);
        let _ = profile::take();
        let t0 = clock();
        for _ in 0..steps {
            let _ = m.step(&parents, &t);
        }
        let total = (clock() - t0) / f64::lossy_from(steps);
        profile::set_enabled(false);
        let ph = profile::take();
        let get = |n: &str| ph.iter().filter(|p| p.0 == n).map(|p| p.1).sum::<f64>() / f64::lossy_from(steps);
        let mm = get("qkv") + get("o") + get("gate_up") + get("down") + get("head");
        println!(
            "M={mrows:>2}: {total:7.2} ms/step | attention {:7.2} | matmuls+head {:7.2} | other {:5.2}",
            get("attention"),
            mm,
            total - get("attention") - mm
        );
    }
    // a 16-token prewarm slice on the context, with and without the head (`prefill_kv`)
    let slice: Vec<u32> = (0..16u32).map(|i| 2000 + i * 13).collect();
    let (mut with, mut without) = (0.0, 0.0);
    for _ in 0..steps {
        let t0 = clock();
        let a = m.prefill(&slice, Some(&snap));
        with += clock() - t0;
        let t0 = clock();
        let b = m.prefill_kv(&slice, Some(&snap));
        without += clock() - t0;
        drop((a, b));
    }
    let n = f64::lossy_from(steps);
    println!("prefill 16 on ctx {ctx}: {:.2} ms, without the head {:.2} ms", with / n, without / n);
}
