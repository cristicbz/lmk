"""Shared model specs, paths, and HuggingFace config helpers for lmk-tiny."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SHARED_DIR = REPO_ROOT / "shared"
LANGUAGES_JSON = SHARED_DIR / "languages.json"
LEXICON_DIR = SHARED_DIR / "lexicon"
EVAL_CORPUS_DIR = REPO_ROOT / "eval" / "corpus"
BUILD_DIR = REPO_ROOT / "build"
SCRATCH_DIR = BUILD_DIR
NG_SRC_DIR = BUILD_DIR / "ng-src"
TT_SRC_DIR = BUILD_DIR / "tt-src"
TD_MODELS_DIR = BUILD_DIR / "td-models"

TEACHER_REPO = "Qwen/Qwen3-ASR-0.6B-hf"
QWEN_VALID = 151_644  # 0..151642 BPE tokens + 151643 <|endoftext|>
QWEN_EOS = 151_643
RMS_EPS = 1e-6
ROPE_THETA = 1_000_000.0


@dataclass(frozen=True)
class Qwen3Config:
    vocab_size: int
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    rms_norm_eps: float = RMS_EPS
    rope_theta: float = ROPE_THETA
    tie_word_embeddings: bool = True
    eos_token_id: int = 0
    max_position_embeddings: int = 2048

    @property
    def q_dim(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.num_key_value_heads * self.head_dim

    def validate_kernel_alignment(self) -> None:
        if self.hidden_size % 32 != 0:
            raise ValueError(f"hidden_size={self.hidden_size} must be a multiple of 32")
        if self.intermediate_size % 32 != 0:
            raise ValueError(f"intermediate_size={self.intermediate_size} must be a multiple of 32")
        if self.head_dim % 32 != 0:
            raise ValueError(f"head_dim={self.head_dim} must be a multiple of 32")
        if self.q_dim % 32 != 0:
            raise ValueError(f"q_dim={self.q_dim} must be a multiple of 32")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(f"heads={self.num_attention_heads} not divisible by kv_heads={self.num_key_value_heads}")
        if self.vocab_size % 8 != 0:
            raise ValueError(f"vocab_size={self.vocab_size} must be a multiple of 8")

    def param_count(self) -> int:
        embed = self.vocab_size * self.hidden_size
        per_layer = (
            self.q_dim * self.hidden_size
            + 2 * self.kv_dim * self.hidden_size
            + self.hidden_size * self.q_dim
            + 3 * self.intermediate_size * self.hidden_size
            + 2 * self.hidden_size
            + 2 * self.head_dim
        )
        return embed + self.num_hidden_layers * per_layer + self.hidden_size

    def to_hf_dict(self) -> dict:
        return {
            "architectures": ["Qwen3ForCausalLM"],
            "model_type": "qwen3",
            "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size,
            "num_hidden_layers": self.num_hidden_layers,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "head_dim": self.head_dim,
            "intermediate_size": self.intermediate_size,
            "hidden_act": "silu",
            "attention_bias": False,
            "attention_dropout": 0.0,
            "rms_norm_eps": self.rms_norm_eps,
            "rope_theta": self.rope_theta,
            "max_position_embeddings": self.max_position_embeddings,
            "tie_word_embeddings": self.tie_word_embeddings,
            "eos_token_id": self.eos_token_id,
            "use_cache": True,
        }

    @classmethod
    def from_hf_dict(cls, d: dict) -> Qwen3Config:
        tc = d.get("text_config") or d
        rs = tc.get("rope_parameters") or tc.get("rope_scaling") or {}
        theta = float(tc.get("rope_theta") or rs.get("rope_theta") or ROPE_THETA)
        head_dim = int(tc.get("head_dim") or tc["hidden_size"] // tc["num_attention_heads"])
        eos = tc.get("eos_token_id", d.get("eos_token_id", 0))
        if isinstance(eos, list):
            eos = eos[0]
        if eos is None:
            eos = QWEN_EOS
        return cls(
            vocab_size=int(tc["vocab_size"]),
            hidden_size=int(tc["hidden_size"]),
            num_hidden_layers=int(tc["num_hidden_layers"]),
            num_attention_heads=int(tc["num_attention_heads"]),
            num_key_value_heads=int(tc["num_key_value_heads"]),
            head_dim=head_dim,
            intermediate_size=int(tc["intermediate_size"]),
            rms_norm_eps=float(tc.get("rms_norm_eps", RMS_EPS)),
            rope_theta=theta,
            tie_word_embeddings=bool(d.get("tie_word_embeddings", tc.get("tie_word_embeddings", True))),
            eos_token_id=int(eos),
            max_position_embeddings=int(tc.get("max_position_embeddings", 2048)),
        )


@dataclass(frozen=True)
class StudentPreset:
    name: str
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    peak_lr: float

    def to_config(self, vocab_size: int, eos_token_id: int) -> Qwen3Config:
        cfg = Qwen3Config(
            vocab_size=vocab_size,
            hidden_size=self.hidden_size,
            num_hidden_layers=self.num_hidden_layers,
            num_attention_heads=self.num_attention_heads,
            num_key_value_heads=self.num_key_value_heads,
            head_dim=self.head_dim,
            intermediate_size=self.intermediate_size,
            eos_token_id=eos_token_id,
        )
        cfg.validate_kernel_alignment()
        return cfg


# All hidden_size, intermediate_size, head_dim are multiples of 32 (lmk-kernels alignment).
STUDENT_PRESETS: dict[str, StudentPreset] = {
    "4m": StudentPreset(
        name="4m",
        hidden_size=192,
        num_hidden_layers=6,
        num_attention_heads=3,
        num_key_value_heads=1,
        head_dim=64,
        intermediate_size=512,
        peak_lr=2.0e-3,
    ),
    "10m": StudentPreset(
        name="10m",
        hidden_size=256,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        intermediate_size=768,
        peak_lr=1.5e-3,
    ),
    "20m": StudentPreset(
        name="20m",
        hidden_size=384,
        num_hidden_layers=10,
        num_attention_heads=6,
        num_key_value_heads=2,
        head_dim=64,
        intermediate_size=1024,
        peak_lr=1.2e-3,
    ),
}


def resolve_teacher_dir() -> Path:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(TEACHER_REPO, local_files_only=True))


def load_languages() -> dict[str, dict]:
    data = json.loads(LANGUAGES_JSON.read_text(encoding="utf-8"))
    return {entry["code"]: entry for entry in data["languages"]}


def get_lang_prompt(lang: str) -> str:
    langs = load_languages()
    if lang not in langs:
        raise ValueError(f"Unknown language code: {lang}")
    return langs[lang]["prompt"] + "\n"
