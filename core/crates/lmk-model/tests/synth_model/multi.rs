//! `step_multi` (one forward over rows that continue different snapshots) on the tiny synthetic
//! model (no model download needed; also run as wasm32 and aarch64):
//!
//! * every row's log-probs (and a score row's teacher-forced log-probs) are bit for bit the ones
//!   a prefill from scratch of the row's whole text gives: rows on the same snapshot, on a
//!   proper prefix of another row's snapshot (same KV arena, shorter run), on branches in their
//!   own arenas, on unrelated chains, with 1-70 tokens each, passes split at the scratch
//!   capacity, every backend, several team sizes, trimmed heads;
//! * rows that keep their KV get the snapshots (and arena placement) sequential prefills would
//!   give; the others leave their bases' arenas alone (the context keeps growing in place);
//! * the trait's default implementation (one prefill / score per row) agrees.

use crate::synth::{Lo, VOCAB, container};
use lmk_kernels::Backend;
use lmk_model::{LanguageModel, Multi, MultiRow, Qwen3Model, Snapshot};

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn model(cap: usize) -> Qwen3Model {
    let mut m = Qwen3Model::from_bytes(&container(Lo::Copy, 2), cap).expect("valid synthetic model");
    m.set_threads(2);
    m
}

/// Pseudo-random tokens.
fn toks(seed: u32, n: usize) -> Vec<u32> {
    let vocab_u32 = u32::try_from(VOCAB).unwrap();
    (0..u32::try_from(n).unwrap())
        .map(|i| (seed.wrapping_mul(2_654_435_761).wrapping_add(i * 40_503) >> 7) % vocab_u32)
        .collect()
}

/// The snapshots of a typing session: the context grown word by word in one arena, a proper
/// prefix of it, parked node snapshots branching from that prefix (one extended in place), and
/// an unrelated chain.
struct Scene {
    ctx: Snapshot,
    base: Snapshot,
    p: Snapshot,
    q: Snapshot,
    other: Snapshot,
    one: Snapshot,
}

fn scene(m: &mut Qwen3Model) -> Scene {
    let t = toks(1, 40);
    let mut s = m.prefill(&t[..12], None);
    for w in t[12..37].chunks(3) {
        s = m.prefill(w, Some(&s));
    }
    let base = s;
    let ctx = m.prefill(&t[37..], Some(&base));
    let p = m.prefill(&[11, 12], Some(&base));
    let q = m.prefill(&[13], Some(&p));
    let other = m.prefill(&toks(2, 9), None);
    let one = m.prefill(&[7], None);
    assert_eq!((ctx.segments(), p.segments(), q.segments()), (1, 2, 2));
    Scene { ctx, base, p, q, other, one }
}

/// A row: base, tokens, keep, score.
type Spec<'a> = (&'a Snapshot, Vec<u32>, bool, bool);

fn rows_of<'a>(specs: &'a [Spec<'a>]) -> Vec<MultiRow<'a, Snapshot>> {
    specs.iter().map(|(b, t, keep, score)| MultiRow { base: *b, tokens: t, keep: *keep, score: *score }).collect()
}

/// The fused search's shapes: boundary rows on the context, node prefills from the context's
/// proper prefix (with the context tail first) and from parked nodes, exact rescoring rows.
fn specs(s: &Scene) -> Vec<Spec<'_>> {
    let tail = s.ctx.tokens()[s.base.len()..].to_vec();
    let with_tail = |path: &[u32]| tail.iter().chain(path).copied().collect::<Vec<u32>>();
    vec![
        (&s.ctx, vec![20], false, false),
        (&s.ctx, vec![21], false, false),
        (&s.base, with_tail(&[22, 23]), true, false),
        (&s.p, vec![24], true, false),
        (&s.q, vec![25, 26], true, true),
        (&s.q, vec![27], true, false),
        (&s.p, vec![28, 29, 30], false, true),
        (&s.other, vec![31, 32], false, false),
        (&s.ctx, vec![33, 34, 35], false, true),
        (&s.one, vec![36], true, true),
        (&s.base, with_tail(&[37]), true, true),
    ]
}

/// Checks a `step_multi` result against prefills from scratch of every row's whole text.
fn check(m: &mut Qwen3Model, specs: &[Spec<'_>], lp: &[f32], scores: &[Vec<f32>], what: &str) {
    let v = m.vocab_size();
    assert_eq!(lp.len(), specs.len() * v);
    for (i, (base, t, _, score)) in specs.iter().enumerate() {
        let mut all = base.tokens();
        all.extend(t);
        let want = m.prefill(&all, None);
        assert_eq!(bits(&lp[i * v..(i + 1) * v]), bits(m.snapshot_logprobs(&want)), "{what}: row {i}");
        if *score {
            // (`score` == prefills position by position: tests/model.rs)
            let fresh = m.prefill(&all[..base.len()], None);
            let (_, want) = m.score(t, Some(&fresh));
            assert!(scores[i][0].is_nan(), "{what}: row {i} lp[0]");
            assert_eq!(bits(&scores[i][1..]), bits(&want[1..]), "{what}: row {i} scores");
        } else {
            assert!(scores[i].is_empty());
        }
    }
}

fn owned(r: Multi<'_, Snapshot>) -> (Vec<f32>, Vec<Option<Snapshot>>, Vec<Vec<f32>>) {
    (r.logprobs.into_owned(), r.snaps, r.scores)
}

/// Row sets whose chains share nothing (unrelated chains among them), share a proper prefix
/// of one arena run (context rows + rows on its prefix and on branches from it), or all of
/// it (rows on the context only: the boundary call).
#[test]
fn multi_rows_equal_prefills_bitwise() {
    let mut m = model(8);
    for be in Backend::available() {
        m.set_backend(be);
        for threads in [1, 3, 8] {
            m.set_threads(threads);
            let s = scene(&mut m);
            let all = specs(&s);
            let related: Vec<Spec<'_>> = all
                .iter()
                .filter(|x| {
                    !std::ptr::eq(x.0, std::ptr::from_ref(&s.other)) && !std::ptr::eq(x.0, std::ptr::from_ref(&s.one))
                })
                .cloned()
                .collect();
            let on_ctx: Vec<Spec<'_>> =
                all.iter().filter(|x| std::ptr::eq(x.0, std::ptr::from_ref(&s.ctx))).cloned().collect();
            for (name, sp) in [("unrelated", &all), ("related", &related), ("context", &on_ctx)] {
                let (lp, snaps, scores) = owned(m.step_multi(&rows_of(sp)));
                check(&mut m, sp, &lp, &scores, &format!("{} threads {threads} {name}", be.name()));
                assert_eq!(snaps.iter().filter(|x| x.is_some()).count(), sp.iter().filter(|x| x.2).count());
            }
        }
    }
}

/// Kept snapshots: the tokens, length, arena placement and log-probs sequential prefills give;
/// they continue like any snapshot. Rows that do not keep their KV leave the context's arena
/// to the context (the next word still extends it in place).
#[test]
fn multi_kept_snapshots_are_prefill_snapshots() {
    let mut m = model(8);
    let s = scene(&mut m);
    let sp = specs(&s);
    let (lp, snaps, _) = owned(m.step_multi(&rows_of(&sp)));
    // the same rows as sequential prefills (keep rows) on an identical second scene
    let s2 = scene(&mut m);
    let sp2 = specs(&s2);
    let v = m.vocab_size();
    for (i, ((base, t, keep, _), snap)) in sp.iter().zip(&snaps).enumerate() {
        assert_eq!(snap.is_some(), *keep, "row {i}");
        let Some(snap) = snap else { continue };
        let seq = m.prefill(&sp2[i].1, Some(sp2[i].0));
        let mut all = base.tokens();
        all.extend(t);
        assert_eq!((snap.len(), snap.tokens()), (all.len(), all.clone()), "row {i}");
        assert_eq!(
            (snap.segments(), snap.kv_reserved_bytes()),
            (seq.segments(), seq.kv_reserved_bytes()),
            "row {i}: arena placement"
        );
        assert!(snap.logprobs().is_none(), "computed on demand");
        assert_eq!(bits(m.snapshot_logprobs(snap)), bits(&lp[i * v..(i + 1) * v]), "row {i}");
        let next = m.prefill(&[40, 41], Some(snap));
        all.extend([40, 41]);
        let want = m.prefill(&all, None);
        assert_eq!(bits(m.snapshot_logprobs(&next)), bits(m.snapshot_logprobs(&want)), "row {i} continued");
    }
    // the context's arena was not claimed by the rows on it: the next word appends in place
    let grown = m.prefill(&[42, 43], Some(&s.ctx));
    assert_eq!(grown.segments(), 1);
}

/// More tokens than one pass holds (`max(capacity, 64)`): rows split across passes, a row of
/// 70 tokens spanning two; then a trimmed head (score targets outside it are -inf).
#[test]
fn multi_passes_and_trimmed_heads() {
    let mut m = model(4);
    let s = scene(&mut m);
    let long = toks(5, 70);
    let mid = toks(6, 30);
    let sp: Vec<Spec<'_>> = vec![
        (&s.ctx, toks(3, 20), false, true),
        (&s.p, toks(4, 25), true, false),
        (&s.q, long.clone(), false, true),
        (&s.base, mid.clone(), true, true),
        (&s.ctx, vec![9], false, false),
    ];
    let (lp, _, scores) = owned(m.step_multi(&rows_of(&sp)));
    check(&mut m, &sp, &lp, &scores, "passes");
    let kept: Vec<u32> = (0..u32::try_from(VOCAB).unwrap()).filter(|i| i % 3 != 1).collect();
    m.set_kept(Some(&kept));
    let s = scene(&mut m);
    let mut sp = specs(&s);
    sp.push((&s.ctx, vec![1, 4], false, true)); // 4 is not kept
    let (lp, _, scores) = owned(m.step_multi(&rows_of(&sp)));
    check(&mut m, &sp, &lp, &scores, "trimmed");
    assert_eq!(scores.last().unwrap()[1], f32::NEG_INFINITY);
    let v = m.vocab_size();
    assert!(lp[..v].iter().enumerate().all(|(i, x)| x.is_finite() == (i % 3 != 1)));
    // a decode session survives a step_multi in between
    m.set_kept(None);
    let s = scene(&mut m);
    m.begin(&s.ctx);
    let a = m.step(&[0, 0], &[5, 6]).to_vec();
    let _ = m.step_multi(&rows_of(&specs(&s)));
    let b = m.step(&[1, 0], &[7, 8]).to_vec();
    m.begin(&s.ctx);
    assert_eq!(bits(m.step(&[0, 0], &[5, 6])), bits(&a));
    assert_eq!(bits(m.step(&[1, 0], &[7, 8])), bits(&b));
    let none = m.step_multi(&[]);
    assert!(none.logprobs.is_empty() && none.snaps.is_empty());
}

/// The trait's default `step_multi` (one prefill / score per row) gives the same results.
#[test]
fn multi_default_implementation_agrees() {
    struct Plain(Qwen3Model);
    impl LanguageModel for Plain {
        type Snapshot = Snapshot;
        fn vocab_size(&self) -> usize {
            self.0.vocab_size()
        }
        fn prefill(&mut self, tokens: &[u32], base: Option<&Snapshot>) -> Snapshot {
            self.0.prefill(tokens, base)
        }
        fn snapshot_logprobs<'a>(&'a self, s: &'a Snapshot) -> &'a [f32] {
            self.0.snapshot_logprobs(s)
        }
        fn begin(&mut self, s: &Snapshot) {
            self.0.begin(s);
        }
        fn step(&mut self, parents: &[usize], tokens: &[u32]) -> &[f32] {
            self.0.step(parents, tokens)
        }
        fn capacity(&self) -> usize {
            self.0.capacity()
        }
        fn set_kept(&mut self, kept: Option<&[u32]>) {
            self.0.set_kept(kept);
        }
    }
    let mut m = model(8);
    let s = scene(&mut m);
    let sp = specs(&s);
    let (lp, snaps, scores) = owned(m.step_multi(&rows_of(&sp)));
    let mut p = Plain(model(8));
    let (lp2, snaps2, scores2) = {
        let r = p.step_multi(&rows_of(&sp));
        (r.logprobs.into_owned(), r.snaps, r.scores)
    };
    assert_eq!(bits(&lp), bits(&lp2));
    assert_eq!(scores.iter().map(|x| bits(x)).collect::<Vec<_>>(), scores2.iter().map(|x| bits(x)).collect::<Vec<_>>());
    for (a, b) in snaps.iter().zip(&snaps2) {
        assert_eq!(a.as_ref().map(Snapshot::tokens), b.as_ref().map(Snapshot::tokens));
    }
}
