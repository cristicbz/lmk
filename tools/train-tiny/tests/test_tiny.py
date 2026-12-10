"""Unit and parity tests for lmk-tiny."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from tiny.config import QWEN_EOS, QWEN_VALID, REPO_ROOT, STUDENT_PRESETS, Qwen3Config
from tiny.data import clean_line
from tiny.model import Qwen3Decoder, load_student
from tiny.quant_sim import (
    QuantRecipe,
    SimQuantDecoder,
    quant_acts,
    quant_dequant_q4_rtn,
    quant_dequant_q4x2,
    quant_dequant_q8_rows,
)
from tiny.train import PermutedTeacherHead, atomic_export_handoff, chunked_kd_step


def _import_lmkconv():
    p = str(REPO_ROOT / "tools" / "lmkconv")
    if p not in sys.path:
        sys.path.insert(0, p)
    from lmkconv import hf as lmk_hf
    from lmkconv import quant as lmk_quant
    from lmkconv import ref as lmk_ref

    return lmk_hf, lmk_quant, lmk_ref


def test_presets_alignment():
    for name, preset in STUDENT_PRESETS.items():
        cfg = preset.to_config(vocab_size=12288, eos_token_id=4)
        cfg.validate_kernel_alignment()
        assert cfg.hidden_size % 32 == 0, name
        assert cfg.intermediate_size % 32 == 0, name
        assert cfg.head_dim % 32 == 0, name
        assert cfg.vocab_size % 8 == 0, name


def test_qwen3_decoder_parity_with_lmkconv_ref():
    """Verify Qwen3Decoder matches tools/lmkconv/lmkconv/ref.py in f32."""
    lmk_hf, _, lmk_ref = _import_lmkconv()
    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        intermediate_size=128,
        eos_token_id=1,
    )
    model = Qwen3Decoder(cfg).eval()

    # Build canonical dict matching lmkconv/hf.py load_decoder
    w = {
        "embed": model.model.embed_tokens.weight.detach().clone(),
        "head": model.model.embed_tokens.weight.detach().clone(),
        "norm": model.model.norm.weight.detach().clone(),
    }
    for i, layer in enumerate(model.model.layers):
        w[f"l{i}.attn_norm"] = layer.input_layernorm.weight.detach().clone()
        w[f"l{i}.mlp_norm"] = layer.post_attention_layernorm.weight.detach().clone()
        w[f"l{i}.q_norm"] = layer.self_attn.q_norm.weight.detach().clone()
        w[f"l{i}.k_norm"] = layer.self_attn.k_norm.weight.detach().clone()
        w[f"l{i}.q"] = layer.self_attn.q_proj.weight.detach().clone()
        w[f"l{i}.k"] = layer.self_attn.k_proj.weight.detach().clone()
        w[f"l{i}.v"] = layer.self_attn.v_proj.weight.detach().clone()
        w[f"l{i}.o"] = layer.self_attn.o_proj.weight.detach().clone()
        w[f"l{i}.gate"] = layer.mlp.gate_proj.weight.detach().clone()
        w[f"l{i}.up"] = layer.mlp.up_proj.weight.detach().clone()
        w[f"l{i}.down"] = layer.mlp.down_proj.weight.detach().clone()

    ref_cfg = lmk_hf.Qwen3Config(
        vocab_size=cfg.vocab_size,
        hidden=cfg.hidden_size,
        layers=cfg.num_hidden_layers,
        heads=cfg.num_attention_heads,
        kv_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        intermediate=cfg.intermediate_size,
        rms_eps=cfg.rms_norm_eps,
        rope_theta=cfg.rope_theta,
        tie_embeddings=True,
        eos_token_id=cfg.eos_token_id,
    )
    ref = lmk_ref.Ref(ref_cfg, w)

    ids = torch.randint(0, cfg.vocab_size, (2, 13))
    with torch.no_grad():
        y_ours = model(ids)
        y_ref = ref.forward(ids)
        sim = SimQuantDecoder(model, QuantRecipe("f32", "f32", "f32", -1, -1, False))
        y_sim = sim.forward(ids)

    assert torch.allclose(y_ours, y_ref, atol=1e-5, rtol=1e-5), (y_ours - y_ref).abs().max()
    assert torch.allclose(y_sim, y_ref, atol=1e-5, rtol=1e-5), (y_sim - y_ref).abs().max()


def test_quant_parity_with_lmkconv():
    """Verify our simulated quantizers match tools/lmkconv/lmkconv/quant.py bit-for-bit."""
    _, lmk_quant, _ = _import_lmkconv()
    torch.manual_seed(7)
    w = torch.randn(64, 128)
    x = torch.randn(4, 128)

    q4, s4 = lmk_quant.quantize_q4_rtn(w, group=32, search=True)
    assert torch.equal(quant_dequant_q4_rtn(w, group=32, search=True), lmk_quant.dequant_q4(q4, s4))

    q4x2, s4x2 = lmk_quant.quantize_q4x2(w, group=32, search=True)
    ref_x2 = lmk_quant.dequant_q4(q4x2[0], s4x2[0]) + lmk_quant.dequant_q4(q4x2[1], s4x2[1])
    assert torch.equal(quant_dequant_q4x2(w, group=32, search=True), ref_x2)

    q8, s8 = lmk_quant.quantize_q8_rows(w)
    assert torch.equal(quant_dequant_q8_rows(w, f16_scale=True), lmk_quant.dequant_q8_rows(q8, s8))

    assert torch.equal(quant_acts(x, group=32), lmk_quant.quant_acts(x, group=32))
    assert torch.equal(quant_acts(x, group=0), lmk_quant.quant_acts(x, group=0))


def test_permuted_teacher_head_and_chunked_kd_grad_parity():
    """Verify exact probability aggregation for OTHER and exact gradient parity of chunked_kd_step."""
    torch.manual_seed(123)
    # Use small teacher vocab = 200 to test exact math; monkeypatch QWEN_VALID locally via subclassing
    t_vocab = 200
    s_vocab = 32  # 31 kept + 1 OTHER
    d_t = 32
    d_s = 32

    t_cfg = Qwen3Config(t_vocab, d_t, 1, 2, 1, 16, 64)
    s_cfg = Qwen3Config(s_vocab, d_s, 1, 2, 1, 16, 64)
    teacher = Qwen3Decoder(t_cfg).eval()
    student_chunked = Qwen3Decoder(s_cfg)
    student_naive = Qwen3Decoder(s_cfg)
    student_naive.load_state_dict(student_chunked.state_dict())

    kept_ids = list(range(0, 31))
    other_ids = list(range(31, t_vocab))

    # Build PermutedTeacherHead manually for small t_vocab
    head = object.__new__(PermutedTeacherHead)
    embed = teacher.model.embed_tokens.weight.detach()
    head.w_kept = embed[kept_ids].contiguous()
    head.w_other = embed[other_ids].contiguous()
    head.vocab_size = s_vocab

    q_ids = torch.randint(0, t_vocab, (3, 12))
    lut = torch.full((t_vocab,), s_vocab - 1, dtype=torch.long)
    for si, qi in enumerate(kept_ids):
        lut[qi] = si

    q_in = q_ids[:, :-1]
    s_in = lut[q_in]
    s_tgt = lut[q_ids[:, 1:]]
    prompt_len = 3

    # 1. Exact teacher prob parity
    with torch.no_grad():
        h_t = teacher.hidden(q_in)[:, prompt_len - 1 :, :].reshape(-1, d_t)
        lp_perm, p_perm = head.log_probs_and_probs(h_t)
        full_logits = F.linear(h_t, embed[:t_vocab]).float()
        full_p = F.softmax(full_logits, dim=-1)
        p_naive = torch.cat([full_p[:, kept_ids], full_p[:, other_ids].sum(dim=-1, keepdim=True)], dim=-1)
        assert torch.allclose(p_perm, p_naive, atol=1e-6, rtol=1e-5)

    # 2. Chunked vs naive backward gradient parity (including tied embed_tokens!)
    alpha = 0.85
    tgt_valid = s_tgt[:, prompt_len - 1 :].reshape(-1)

    # Naive
    student_naive.zero_grad()
    h_sn = student_naive.hidden(s_in)[:, prompt_len - 1 :, :].reshape(-1, d_s)
    logits_sn = student_naive.logits(h_sn).float()
    logp_sn = F.log_softmax(logits_sn, dim=-1)
    kl_naive = (p_naive * (p_naive.clamp_min(1e-30).log() - logp_sn)).sum(dim=-1).mean()
    ce_naive = F.nll_loss(logp_sn, tgt_valid)
    loss_naive = alpha * kl_naive + (1.0 - alpha) * ce_naive
    loss_naive.backward()

    # Chunked (chunk_tokens=7 to exercise uneven chunks!)
    student_chunked.zero_grad()
    h_sc = student_chunked.hidden(s_in)[:, prompt_len - 1 :, :].reshape(-1, d_s)
    m = chunked_kd_step(
        h_t_valid=h_t,
        teacher_head=head,
        students=[student_chunked],
        h_s_valids=[h_sc],
        target_s_valid=tgt_valid,
        alpha_kd=alpha,
        chunk_tokens=7,
        use_bf16_head=False,
    )
    assert abs(m[0]["loss"] - float(loss_naive.item())) < 1e-5

    for (name, pn), (_, pc) in zip(student_naive.named_parameters(), student_chunked.named_parameters(), strict=True):
        assert pn.grad is not None and pc.grad is not None, name
        diff = (pn.grad - pc.grad).abs().max().item()
        assert diff < 1e-5, f"Grad mismatch on {name}: max diff {diff}"


def test_atomic_handoff_contract(tmp_path: Path):
    vocab_size = 64
    qwen_ids = [10, 20, QWEN_EOS] + list(range(100, 100 + vocab_size - 4)) + [-1]
    eos_student = qwen_ids.index(QWEN_EOS)
    cfg = Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        intermediate_size=64,
        eos_token_id=eos_student,
    )
    cfg.validate_kernel_alignment()
    model = Qwen3Decoder(cfg)
    vmap = {
        "qwen_ids": qwen_ids,
        "other": vocab_size - 1,
        "eos_student_id": eos_student,
        "lang": "en",
        "vocab_size": vocab_size,
        "forced_count": 3,
        "coverage": {"val_keyboard": {"token_cov": 0.99}},
    }
    out = atomic_export_handoff(
        export_name="tiny-en-test",
        student=model,
        cfg=cfg,
        vmap=vmap,
        train_meta={"tokens_seen": 1000},
        save_dtype=torch.float32,
        out_root=tmp_path,
    )
    assert (out / "config.json").is_file()
    assert (out / "model.safetensors").is_file()
    assert (out / "vocab_map.json").is_file()
    assert (out / "train.json").is_file()

    loaded_cfg = json.loads((out / "config.json").read_text())
    assert loaded_cfg["model_type"] == "qwen3"
    assert loaded_cfg["tie_word_embeddings"] is True
    assert loaded_cfg["eos_token_id"] == eos_student

    reloaded, rvmap = load_student(out, device="cpu", dtype=torch.float32)
    assert rvmap["qwen_ids"][rvmap["other"]] == -1
    assert rvmap["qwen_ids"][loaded_cfg["eos_token_id"]] == QWEN_EOS
    for k, v in model.state_dict().items():
        assert torch.equal(v, reloaded.state_dict()[k]), k


def test_clean_line_ro_cedilla():
    assert clean_line("- <i>Bună dimineaţa, aşa este!</i>", "ro", "subtitles") == "Bună dimineața, așa este!"
    assert clean_line("♪ ♪", "en", "subtitles") is None
    assert clean_line("   Hello   world  ", "en", "tatoeba") == "Hello world"
    assert QWEN_VALID == 151_644


def test_fused_teacher_parity_cpu():
    from tiny.fast_teacher import FusedQwen3Teacher

    torch.manual_seed(99)
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        intermediate_size=128,
        eos_token_id=1,
    )
    base = Qwen3Decoder(cfg).eval()
    fused = FusedQwen3Teacher(base).eval()
    ids = torch.randint(0, cfg.vocab_size, (2, 11))
    with torch.no_grad():
        h_base = base.hidden(ids)
        h_fused = fused.hidden(ids)
    assert torch.allclose(h_base, h_fused, atol=1e-5, rtol=1e-5), (h_base - h_fused).abs().max()


def test_extract_word_cases_and_canon():
    from tiny.eval_metrics import canon_word, extract_word_cases

    assert canon_word("don’t", "en") == "don't"
    assert canon_word("şcoală", "ro") == "școală"
    cases = extract_word_cases(["Voy tarde, ¿me ayudas?", "I'm home."], "es")
    words = [w for _, w in cases]
    assert words == ["Voy", "tarde", "me", "ayudas", "I'm", "home"]
    assert cases[2][0].endswith("¿")


def test_verify_handoff_roundtrip(tmp_path: Path):
    from tokenizers import Tokenizer

    from tiny.config import get_lang_prompt, resolve_teacher_dir
    from tiny.verify_handoff import verify_handoff

    tk = Tokenizer.from_file(str(resolve_teacher_dir() / "tokenizer.json"))
    prompt_ids = tk.encode(get_lang_prompt("en"), add_special_tokens=False).ids
    forced = list(dict.fromkeys(prompt_ids + [QWEN_EOS]))
    vocab_size = 64
    qids = list(forced)
    for tid in range(500):
        if tid not in forced:
            qids.append(tid)
        if len(qids) == vocab_size - 1:
            break
    qids.append(-1)
    eos_student = qids.index(QWEN_EOS)
    cfg = Qwen3Config(vocab_size, 32, 2, 2, 1, 32, 64, eos_token_id=eos_student)
    model = Qwen3Decoder(cfg)
    vmap = {
        "qwen_ids": qids,
        "other": vocab_size - 1,
        "eos_student_id": eos_student,
        "lang": "en",
        "vocab_size": vocab_size,
        "forced_count": len(forced),
        "coverage": {},
    }
    out = atomic_export_handoff("tiny-en-unit", model, cfg, vmap, {"tokens_seen": 42}, out_root=tmp_path)
    info = verify_handoff(out)
    assert info["ok"] is True
    assert info["params"] == cfg.param_count()
    assert len(info["top5_preds"]) == 5


def test_eval_next_word_accuracy_scripted():
    """Verify beam search word reconstruction & scoring on a deterministic scripted LM."""
    from tokenizers import Tokenizer

    from tiny.config import resolve_teacher_dir
    from tiny.eval_metrics import VocabClassifier, eval_next_word_accuracy
    from tiny.vocab import build_qwen_to_student_lut, load_token_bytes

    tdir = resolve_teacher_dir()
    tk = Tokenizer.from_file(str(tdir / "tokenizer.json"))
    tb = load_token_bytes(tdir)

    # Build tiny vocab containing prompt + "Hello", " world", " ", "." + EOS
    needed_strs = ["English text:\n", "Hello", " world", " ", ".", " wor", "ld"]
    kept: list[int] = []
    for s in needed_strs:
        for tid in tk.encode(s, add_special_tokens=False).ids:
            if tid not in kept:
                kept.append(tid)
    if QWEN_EOS not in kept:
        kept.append(QWEN_EOS)
    cand = 500
    while len(kept) % 8 != 7:
        if cand not in kept:
            kept.append(cand)
        cand += 1
    qids = kept + [-1]
    vmap = {"qwen_ids": qids, "other": len(qids) - 1, "vocab_size": len(qids)}
    lut = build_qwen_to_student_lut(vmap)
    vc = VocabClassifier(qids, tb, other_idx=vmap["other"])

    s_hello = int(lut[tk.encode("Hello", add_special_tokens=False).ids[0]])
    s_world = int(lut[tk.encode(" world", add_special_tokens=False).ids[0]])
    s_space = int(lut[tk.encode(" ", add_special_tokens=False).ids[0]])
    v = len(qids)

    def scripted_lp(x: torch.Tensor, last_pos: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        logits = torch.full((b, v), -10.0)
        for i in range(b):
            last_tok = int(x[i, int(last_pos[i])].item())
            if last_tok == s_hello:
                logits[i, s_space] = 5.0
                logits[i, s_world] = 4.0
            elif last_tok == s_world:
                logits[i, s_space] = 5.0
            else:
                logits[i, s_hello] = 5.0
                logits[i, s_world] = 4.0
        return F.log_softmax(logits, dim=-1)

    res = eval_next_word_accuracy(
        lines=["Hello world"],
        lang="en",
        tk=tk,
        forward_last_logprobs=scripted_lp,
        vc=vc,
        lut_np=lut,
        device=torch.device("cpu"),
    )
    assert res["n_words"] == 2
    assert res["word_top1"] == 1.0
    assert res["word_top3"] == 1.0
