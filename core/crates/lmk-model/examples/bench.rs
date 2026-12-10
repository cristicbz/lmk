//! Native timing of the Qwen3 decoder (prefill + beam decode steps with the trimmed head).
//!
//!   cargo run --release -p lmk-model --example bench -- [--model-dir models/qwen3-asr-0.6b]
//!       [--threads N] [--ms 1,4,8,16,32] [--steps 5] [--keep en,ro] [--ctx 64] [--f32]
//!
//! On x86 this runs the portable (scalar) kernels: it checks the pipeline, not phone speed.
//! On aarch64 (Android / Linux) it uses the NEON dotprod kernels.

use std::time::Instant;

use lmk_model::model::kept_ids;
use lmk_model::{LanguageModel, Qwen3Model};
use lmk_num::LossyFrom;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |k: &str| args.iter().position(|a| a == k).map(|i| args[i + 1].clone());
    let dir = arg("--model-dir").unwrap_or_else(|| "../models/qwen3-asr-0.6b".into());
    let ms: Vec<usize> =
        arg("--ms").unwrap_or_else(|| "1,4,8,16".into()).split(',').map(|x| x.parse().unwrap()).collect();
    let steps: usize = arg("--steps").map_or(5, |x| x.parse().unwrap());
    let ctx: usize = arg("--ctx").map_or(64, |x| x.parse().unwrap());
    let keep = arg("--keep").unwrap_or_else(|| "en,ro".into());
    if let Some(t) = arg("--threads") {
        rayon::ThreadPoolBuilder::new().num_threads(t.parse().unwrap()).build_global().unwrap();
    }
    let t0 = Instant::now();
    let bytes = std::fs::read(format!("{dir}/model.lmq4")).expect("model.lmq4");
    let t_read = t0.elapsed();
    let mut m = Qwen3Model::from_bytes(&bytes, 32).expect("model");
    drop(bytes);
    eprintln!(
        "load: read {:.0} ms, parse+pack {:.0} ms; backend {}, threads {}, resident {:.0} MB",
        t_read.as_secs_f64() * 1e3,
        t0.elapsed().saturating_sub(t_read).as_secs_f64() * 1e3,
        m.backend().name(),
        m.threads(),
        f64::lossy_from(m.resident_bytes()) / 1e6
    );
    if args.iter().any(|a| a == "--f32") {
        m.set_mode(lmk_model::model::Mode::F32);
    }
    if keep != "full" {
        let maps: Vec<Vec<u8>> = std::iter::once("always")
            .chain(keep.split(','))
            .map(|n| std::fs::read(format!("{dir}/keep/{n}.bin")).expect("keep bitmap"))
            .collect();
        let refs: Vec<&[u8]> = maps.iter().map(Vec::as_slice).collect();
        let ids = kept_ids(&refs, m.vocab_size());
        let t = Instant::now();
        m.set_kept(Some(&ids));
        eprintln!("kept {} ids ({keep}): set_kept {:.1} ms", ids.len(), t.elapsed().as_secs_f64() * 1e3);
    }
    let vocab = u32::try_from(m.vocab_size()).unwrap();
    let toks: Vec<u32> = (0..u32::try_from(ctx).unwrap()).map(|i| (1000 + i.wrapping_mul(7919)) % vocab).collect();
    let _ = m.prefill(&toks[..toks.len().min(8)], None); // warm-up
    let t = Instant::now();
    let snap = m.prefill(&toks, None);
    let pre = t.elapsed().as_secs_f64() * 1e3;
    println!("prefill {ctx} tokens: {pre:.1} ms ({:.1} tok/s)", f64::lossy_from(ctx) / pre * 1e3);
    for &mrows in &ms {
        m.begin(&snap);
        let _ = m.step(&[0], &[264 % vocab]);
        // fork the single row into mrows rows, then time steps that continue every row
        let toks: Vec<u32> = (0..u32::try_from(mrows).unwrap()).map(|i| (300 + i) % vocab).collect();
        let _ = m.step(&vec![0; mrows], &toks);
        let parents: Vec<usize> = (0..mrows).collect();
        let t = Instant::now();
        for _ in 0..steps {
            let _ = m.step(&parents, &toks);
        }
        let per = t.elapsed().as_secs_f64() * 1e3 / f64::lossy_from(steps);
        println!("decode step M={mrows:>2}: {per:7.2} ms/step, {:7.1} rows/s", f64::lossy_from(mrows) / per * 1e3);
    }
}
