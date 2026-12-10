//! Token-trie LM scoring (`emoji.TokenTrie` / `emoji.score_trie`): log P(spelling | prefix)
//! for many candidate spellings that share token prefixes, one trie level per decoder step,
//! best-first with admissible pruning. Used by emoji ranking and `rank`.

use std::collections::{BTreeMap, BTreeSet};

use lmk_core::align::{NEG_INF, logaddexp, py_max};

use crate::LanguageModel;
use crate::rows::{ModelDecoder, Row};
use crate::util::nth_largest;

/// Token trie over candidate spellings; node 0 is the root (the loaded prefix).
#[derive(Clone, Debug, Default)]
pub struct TokenTrie {
    /// Parent node id (`usize::MAX` for root).
    pub parent: Vec<usize>,
    /// Token id on the incoming edge (`u32::MAX` for root).
    pub token: Vec<u32>,
    /// Node depth in tokens (0 for root).
    pub depth: Vec<usize>,
    /// Children in insertion order.
    pub children: Vec<Vec<(u32, usize)>>,
    /// Item ids terminating at each node.
    pub items: Vec<Vec<usize>>,
    /// Item → node.
    pub leaf: Vec<usize>,
}

impl TokenTrie {
    /// Creates an empty trie with only the root node.
    pub fn new() -> Self {
        Self {
            parent: vec![usize::MAX],
            token: vec![u32::MAX],
            depth: vec![0],
            children: vec![Vec::new()],
            items: vec![Vec::new()],
            leaf: Vec::new(),
        }
    }

    /// Adds an item spelled by `path`; returns the item id.
    pub fn add(&mut self, path: &[u32]) -> usize {
        let mut node = 0;
        for &t in path {
            let next = self.children[node].iter().find(|c| c.0 == t).map(|c| c.1);
            node = if let Some(n) = next {
                n
            } else {
                let n = self.parent.len();
                self.parent.push(node);
                self.token.push(t);
                self.depth.push(self.depth[node] + 1);
                self.children.push(Vec::new());
                self.items.push(Vec::new());
                self.children[node].push((t, n));
                n
            };
        }
        let item = self.leaf.len();
        self.leaf.push(node);
        self.items[node].push(item);
        item
    }

    /// Returns the total number of nodes in the trie.
    pub fn n_nodes(&self) -> usize {
        self.parent.len()
    }

    /// Relabels the root's only child (every path starts with the same token).
    pub fn retarget_root(&mut self, token: u32) {
        assert_eq!(self.children[0].len(), 1, "retarget_root needs exactly one root child");
        let child = self.children[0][0].1;
        self.children[0][0].0 = token;
        self.token[child] = token;
    }
}

/// What a spelling's score includes after its last token.
#[derive(Clone, Debug, PartialEq)]
pub enum EndMode {
    /// Nothing (the spelling's own probability).
    None,
    /// `log(1 - P(next token in ids))`: the emoji ends there (ids continue it: ZWJ, VS16, tags).
    NotContinued(Vec<u32>),
    /// `log P(next token is a word boundary)` (sorted boundary ids): `rank`.
    Boundary(std::rc::Rc<[u32]>),
}

/// Scores per item (NaN = pruned) and upper bounds.
#[derive(Clone, Debug)]
pub struct TrieScores {
    /// Exact log-probability per item (`NaN` when pruned).
    pub exact: Vec<f64>,
    /// Admissible upper-bound log-probability per item.
    pub bound: Vec<f64>,
    /// Total decoder steps executed.
    pub steps: usize,
    /// Total best-first expansion passes executed.
    pub passes: usize,
}

/// `log P(item spelling | prefix)` for the items of `trie`, best-first with pruning
/// (`emoji.score_trie`). `owner[item]` groups the spellings of one candidate (their
/// probabilities add up); `bonus[item]` (<= 0) is added for ranking. Rows of a step are trie
/// nodes at one depth; nodes are expanded by their upper bound `log P(node) + best bonus below
/// it`; nodes that cannot reach the `n`-th best candidate (or come within `margin` of the best)
/// are dropped; nodes left over when a level is full are picked up by later passes.
pub fn score_trie<M: LanguageModel>(
    dec: &mut ModelDecoder<'_, M>,
    trie: &TokenTrie,
    owner: &[usize],
    bonus: &[f64],
    n: usize,
    end: &EndMode,
    cancel: &dyn Fn() -> bool,
    max_steps: usize,
    margin: f64,
) -> TrieScores {
    struct St<'a> {
        exact: &'a mut Vec<f64>,
        cand_lm: &'a mut Vec<Option<f64>>,
        cand_order: &'a mut Vec<usize>,
    }
    fn settle(st: &mut St<'_>, owner: &[usize], item: usize, value: f64) {
        if !st.exact[item].is_nan() {
            return;
        }
        st.exact[item] = value;
        let c = owner[item];
        st.cand_lm[c] = Some(match st.cand_lm[c] {
            None => {
                st.cand_order.push(c);
                logaddexp(NEG_INF, value)
            }
            Some(v) => logaddexp(v, value),
        });
    }
    let nn = trie.n_nodes();
    let mut logp = vec![f64::NAN; nn];
    logp[0] = 0.0;
    let mut expanded = vec![false; nn];
    let end_mode = *end != EndMode::None;
    let need_row: Vec<bool> =
        (0..nn).map(|x| !trie.children[x].is_empty() || (end_mode && !trie.items[x].is_empty())).collect();
    let max_gen = dec.max_gen;
    let cap = dec.capacity();
    let mut best = vec![NEG_INF; nn];
    for (item, &node) in trie.leaf.iter().enumerate() {
        best[node] = py_max(best[node], bonus[item]);
    }
    for x in (1..nn).rev() {
        let par = trie.parent[x];
        if best[x] > best[par] {
            best[par] = best[x];
        }
    }
    let n_items = trie.leaf.len();
    let mut exact = vec![f64::NAN; n_items];
    let n_cands = owner.iter().copied().max().map_or(0, |m| m + 1);
    let mut cand_lm: Vec<Option<f64>> = vec![None; n_cands];
    let mut cand_order: Vec<usize> = Vec::new();
    let mut cand_bonus = vec![0.0; n_cands];
    for item in 0..n_items {
        cand_bonus[owner[item]] = bonus[item];
    }
    let mut frontier: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();

    let threshold = |cand_lm: &[Option<f64>], cand_order: &[usize]| -> f64 {
        if cand_order.is_empty() {
            return NEG_INF;
        }
        let vals: Vec<f64> = cand_order.iter().map(|&c| cand_lm[c].expect("settled") + cand_bonus[c]).collect();
        let top0 = vals.iter().copied().fold(NEG_INF, py_max);
        py_max(top0 - margin, nth_largest(&vals, n).unwrap_or(NEG_INF))
    };
    // `known(x, value)`
    macro_rules! known {
        ($x:expr, $value:expr) => {{
            let (x, value): (usize, f64) = ($x, $value);
            logp[x] = value;
            if !end_mode {
                let mut st = St { exact: &mut exact, cand_lm: &mut cand_lm, cand_order: &mut cand_order };
                for &item in &trie.items[x] {
                    settle(&mut st, owner, item, value);
                }
            }
            if need_row[x] && trie.depth[x] <= max_gen && value > NEG_INF {
                frontier.entry(trie.depth[x]).or_default().insert(x);
            }
        }};
    }
    let prio = |logp: &[f64], x: usize| logp[x] + best[x];
    let mut steps = 0;
    let mut passes = 0;
    {
        // the root's distribution is the snapshot's
        let rows = dec.begin();
        let root = rows.get(0);
        let kids: Vec<(u32, usize)> = trie.children[0].clone();
        let vals: Vec<f64> = kids.iter().map(|&(t, _)| f64::from(root.at(t))).collect();
        for ((_, c), v) in kids.into_iter().zip(vals) {
            known!(c, v);
        }
    }
    expanded[0] = true;
    while steps < max_steps {
        if cancel() {
            break;
        }
        let thr = threshold(&cand_lm, &cand_order);
        frontier.retain(|_, s| {
            s.retain(|&x| prio(&logp, x) >= thr);
            !s.is_empty()
        });
        if frontier.is_empty() {
            break;
        }
        // plan: the best frontier nodes plus the ancestors they need, <= cap nodes per depth
        let mut plan: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
        let mut todo: Vec<usize> = frontier.values().flat_map(|s| s.iter().copied()).collect();
        todo.sort_by(|&a, &b| prio(&logp, b).partial_cmp(&prio(&logp, a)).unwrap_or(std::cmp::Ordering::Equal));
        for &x in &todo {
            let mut chain = Vec::new();
            let mut a = x;
            while a > 0 && !plan.get(&trie.depth[a]).is_some_and(|s| s.contains(&a)) {
                chain.push(a);
                a = trie.parent[a];
            }
            if chain.iter().all(|&a| plan.get(&trie.depth[a]).map_or(0, BTreeSet::len) < cap) {
                for &a in &chain {
                    plan.entry(trie.depth[a]).or_default().insert(a);
                }
            }
        }
        passes += 1;
        let _ = dec.begin();
        let mut prev: std::collections::HashMap<usize, usize> = [(0, 0)].into();
        let mut d = 1;
        while d <= max_gen && steps < max_steps {
            let empty = BTreeSet::new();
            let planned = plan.get(&d).unwrap_or(&empty);
            let mut rows: Vec<usize> = planned.iter().copied().collect();
            rows.sort_by(|&a, &b| prio(&logp, b).partial_cmp(&prio(&logp, a)).unwrap_or(std::cmp::Ordering::Equal));
            if rows.len() < cap {
                let thr = threshold(&cand_lm, &cand_order);
                let mut extra: Vec<usize> = frontier.get(&d).map_or_default(|s| {
                    s.iter()
                        .copied()
                        .filter(|x| {
                            !planned.contains(x) && prev.contains_key(&trie.parent[*x]) && prio(&logp, *x) >= thr
                        })
                        .collect()
                });
                extra
                    .sort_by(|&a, &b| prio(&logp, b).partial_cmp(&prio(&logp, a)).unwrap_or(std::cmp::Ordering::Equal));
                extra.truncate(cap - rows.len());
                rows.extend(extra);
            }
            rows.retain(|x| prev.contains_key(&trie.parent[*x]));
            if rows.is_empty() || cancel() {
                break;
            }
            let parents: Vec<usize> = rows.iter().map(|x| prev[&trie.parent[*x]]).collect();
            let tokens: Vec<u32> = rows.iter().map(|&x| trie.token[x]).collect();
            let lp = dec.step(&parents, &tokens);
            steps += 1;
            // expand: children log-probs (and end log-probs) from the rows' distributions
            let mut kids: Vec<(usize, f64)> = Vec::new();
            for (r, &x) in rows.iter().enumerate() {
                if expanded[x] {
                    continue;
                }
                let row = lp.get(r);
                for &(t, c) in &trie.children[x] {
                    if logp[c].is_nan() {
                        kids.push((c, f64::from(row.at(t))));
                    }
                }
            }
            let mut ends: Vec<(usize, f64)> = Vec::new();
            if end_mode {
                for (r, &x) in rows.iter().enumerate() {
                    if !trie.items[x].is_empty() && !expanded[x] {
                        ends.push((x, end_logp(lp.get(r), end)));
                    }
                }
            }
            for (c, v) in kids {
                let base = logp[trie.parent[c]];
                known!(c, base + v);
            }
            for (x, e) in ends {
                let mut st = St { exact: &mut exact, cand_lm: &mut cand_lm, cand_order: &mut cand_order };
                for &item in &trie.items[x] {
                    settle(&mut st, owner, item, logp[x] + e);
                }
            }
            for &x in &rows {
                expanded[x] = true;
                if let Some(s) = frontier.get_mut(&trie.depth[x]) {
                    s.remove(&x);
                }
            }
            prev = rows.iter().enumerate().map(|(r, &x)| (x, r)).collect();
            d += 1;
        }
    }
    let mut bound = vec![f64::NAN; n_items];
    for (item, &node) in trie.leaf.iter().enumerate() {
        let mut x = node;
        while logp[x].is_nan() {
            x = trie.parent[x];
        }
        bound[item] = logp[x];
    }
    TrieScores { exact, bound, steps, passes }
}

fn end_logp(row: Row<'_>, end: &EndMode) -> f64 {
    match end {
        EndMode::None => 0.0,
        EndMode::NotContinued(ids) => {
            let v = f64::from(crate::util::logsumexp_f32(ids.iter().map(|&i| row.at(i))));
            (-(v.min(-1e-6)).exp()).ln_1p()
        }
        EndMode::Boundary(ids) => f64::from(row.boundary(ids)),
    }
}
