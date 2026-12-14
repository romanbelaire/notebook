"""Critic: miniLLM encoder → MLP (two hidden) → scalar V(s, tool_set).

Cold start uses soft heuristic shortlist (recency · schema · retrieval).
CPU-friendly: default encoder is a deterministic hash projection (no GPU,
no HF download). Optional SentenceTransformer MiniLM when explicitly enabled.
Fail loud — no silent fallbacks that hide missing checkpoints.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

# MiniLM-L6-v2 embedding width
ENCODER_DIM = 384
HIDDEN1 = 256
HIDDEN2 = 128

# Default critic checkpoint written by overnight train; runtime loads if present.
DEFAULT_CHECKPOINT_PATH = os.path.join("db", "harness_critic.ckpt.json")

_critic: MiniLlmMlpCritic | None = None


@dataclass
class ToolSetCandidate:
    """A candidate action a = tool_set (+ packing provenance)."""

    set_id: str
    tools: list[str]
    provenance: str  # e.g. path | retrieval | mentions | heuristic
    context_keys: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def describe(self) -> str:
        tools = ",".join(self.tools) if self.tools else "(none)"
        keys = ",".join(self.context_keys)
        return f"set={self.set_id} provenance={self.provenance} tools=[{tools}] keys=[{keys}]"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CriticScore:
    set_id: str
    v: float
    rank: int
    cold_start: bool
    components: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Encoder(Protocol):
    dim: int

    def encode(self, text: str) -> list[float]:
        ...


class HashMiniEncoder:
    """Deterministic CPU stub for miniLLM-width embeddings. No model load."""

    dim: int = ENCODER_DIM

    def encode(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        if not text:
            return vec
        tokens = re.findall(r"[a-z0-9_]+", text.lower())
        if not tokens:
            tokens = [text]
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            for i in range(0, len(digest) - 3, 4):
                idx = int.from_bytes(digest[i : i + 2], "little") % self.dim
                sign = 1.0 if digest[i + 2] % 2 == 0 else -1.0
                mag = (digest[i + 3] + 1) / 256.0
                vec[idx] += sign * mag
        norm = math.sqrt(sum(x * x for x in vec))
        if norm == 0.0:
            raise RuntimeError("HashMiniEncoder produced zero vector for non-empty text")
        return [x / norm for x in vec]


class SentenceTransformerEncoder:
    """Optional real MiniLM encoder. Loads on first encode — CPU only."""

    dim: int = ENCODER_DIM

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model = None

    def encode(self, text: str) -> list[float]:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
            self._model.to("cpu")
        emb = self._model.encode([text], device="cpu")[0]
        return [float(x) for x in emb]


class MlpValueHead:
    """MLP: Linear(d→h1)→ReLU→Linear(h1→h2)→ReLU→Linear(h2→1)."""

    def __init__(
        self,
        in_dim: int = ENCODER_DIM,
        h1: int = HIDDEN1,
        h2: int = HIDDEN2,
        seed: int = 0,
    ) -> None:
        self.in_dim = in_dim
        self.h1 = h1
        self.h2 = h2
        rng = _Lcg(seed)
        self.w1 = _rand_matrix(rng, h1, in_dim, scale=1.0 / math.sqrt(in_dim))
        self.b1 = [0.0] * h1
        self.w2 = _rand_matrix(rng, h2, h1, scale=1.0 / math.sqrt(h1))
        self.b2 = [0.0] * h2
        self.w3 = _rand_matrix(rng, 1, h2, scale=1.0 / math.sqrt(h2))
        self.b3 = [0.0]

    def forward(self, x: list[float]) -> float:
        if len(x) != self.in_dim:
            raise ValueError(f"expected dim {self.in_dim}, got {len(x)}")
        h1 = [_relu(_dot(self.w1[i], x) + self.b1[i]) for i in range(self.h1)]
        h2 = [_relu(_dot(self.w2[i], h1) + self.b2[i]) for i in range(self.h2)]
        return _dot(self.w3[0], h2) + self.b3[0]

    def forward_cache(self, x: list[float]) -> tuple[float, list[float], list[float]]:
        """Forward pass returning (v, h1, h2) for SGD updates. CPU only."""
        if len(x) != self.in_dim:
            raise ValueError(f"expected dim {self.in_dim}, got {len(x)}")
        h1 = [_relu(_dot(self.w1[i], x) + self.b1[i]) for i in range(self.h1)]
        h2 = [_relu(_dot(self.w2[i], h1) + self.b2[i]) for i in range(self.h2)]
        v = _dot(self.w3[0], h2) + self.b3[0]
        return v, h1, h2

    def sgd_step(self, x: list[float], target: float, lr: float) -> float:
        """One MSE SGD step on (x → V). Returns squared error before update."""
        if lr <= 0.0:
            raise ValueError(f"lr must be > 0, got {lr}")
        v, h1, h2 = self.forward_cache(x)
        err = v - target
        loss = err * err
        # L = (v - target)^2 ; dL/dv = 2*(v-target)
        dv = 2.0 * err

        # Gradients computed against current weights, then applied (no in-place race).
        gw3 = [dv * h2[j] for j in range(self.h2)]
        gb3 = dv
        dh2 = [dv * self.w3[0][j] if h2[j] > 0.0 else 0.0 for j in range(self.h2)]
        gw2 = [[dh2[i] * h1[j] for j in range(self.h1)] for i in range(self.h2)]
        gb2 = list(dh2)
        dh1 = [0.0] * self.h1
        for j in range(self.h1):
            if h1[j] <= 0.0:
                continue
            s = 0.0
            for i in range(self.h2):
                s += self.w2[i][j] * dh2[i]
            dh1[j] = s
        gw1 = [[dh1[i] * x[j] for j in range(self.in_dim)] for i in range(self.h1)]
        gb1 = list(dh1)

        for j in range(self.h2):
            self.w3[0][j] -= lr * gw3[j]
        self.b3[0] -= lr * gb3
        for i in range(self.h2):
            for j in range(self.h1):
                self.w2[i][j] -= lr * gw2[i][j]
            self.b2[i] -= lr * gb2[i]
        for i in range(self.h1):
            for j in range(self.in_dim):
                self.w1[i][j] -= lr * gw1[i][j]
            self.b1[i] -= lr * gb1[i]
        return loss

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "in_dim": self.in_dim,
            "h1": self.h1,
            "h2": self.h2,
            "w1": self.w1,
            "b1": self.b1,
            "w2": self.w2,
            "b2": self.b2,
            "w3": self.w3,
            "b3": self.b3,
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> MlpValueHead:
        mlp = cls(in_dim=state["in_dim"], h1=state["h1"], h2=state["h2"], seed=0)
        mlp.w1 = state["w1"]
        mlp.b1 = state["b1"]
        mlp.w2 = state["w2"]
        mlp.b2 = state["b2"]
        mlp.w3 = state["w3"]
        mlp.b3 = state["b3"]
        if len(mlp.w1) != mlp.h1 or len(mlp.w1[0]) != mlp.in_dim:
            raise ValueError("checkpoint w1 shape mismatch")
        if len(mlp.w2) != mlp.h2 or len(mlp.w2[0]) != mlp.h1:
            raise ValueError("checkpoint w2 shape mismatch")
        if len(mlp.w3) != 1 or len(mlp.w3[0]) != mlp.h2:
            raise ValueError("checkpoint w3 shape mismatch")
        return mlp


class MiniLlmMlpCritic:
    """score(s, tool_set) → V; rank(s, candidates) ordered by V.

    Architecture: miniLLM encoder → MLP (two hidden) → scalar value head.
    Until a trained checkpoint exists, `cold_start=True` and heuristic components
    dominate the soft shortlist (same interface, no hard gate).
    """

    def __init__(
        self,
        encoder: Encoder | None = None,
        mlp: MlpValueHead | None = None,
        *,
        checkpoint_path: str | None = None,
        use_sentence_transformer: bool = False,
        encoder_kind: str = "hash",
    ) -> None:
        if encoder is not None:
            self.encoder = encoder
            self.encoder_kind = encoder_kind
        elif use_sentence_transformer:
            self.encoder = SentenceTransformerEncoder()
            self.encoder_kind = "sentence_transformer"
        else:
            self.encoder = HashMiniEncoder()
            self.encoder_kind = "hash"
        self.mlp = mlp if mlp is not None else MlpValueHead(in_dim=self.encoder.dim)
        self.checkpoint_path = checkpoint_path
        self.cold_start = True
        if checkpoint_path is not None:
            self.load_checkpoint(checkpoint_path)

    def _pair_text(self, state_text: str, tool_set: ToolSetCandidate) -> str:
        return f"STATE:\n{state_text}\n\nTOOL_SET:\n{tool_set.describe()}"

    def encode_pair(self, state_text: str, tool_set: ToolSetCandidate) -> list[float]:
        return self.encoder.encode(self._pair_text(state_text, tool_set))

    def score(self, state_text: str, tool_set: ToolSetCandidate) -> CriticScore:
        components = heuristic_components(state_text, tool_set)
        emb = self.encode_pair(state_text, tool_set)
        v_mlp = self.mlp.forward(emb)
        if self.cold_start:
            # Soft mix: heuristic primary, MLP stub as tiny explore signal
            v = (
                0.5 * components["recency"]
                + 0.3 * components["schema"]
                + 0.2 * components["retrieval"]
                + 0.05 * math.tanh(v_mlp)
            )
        else:
            v = v_mlp
        return CriticScore(
            set_id=tool_set.set_id,
            v=float(v),
            rank=-1,
            cold_start=self.cold_start,
            components=components,
        )

    def rank(
        self, state_text: str, candidates: list[ToolSetCandidate]
    ) -> list[CriticScore]:
        if not candidates:
            raise ValueError("rank() requires at least one candidate tool set")
        scored = [self.score(state_text, c) for c in candidates]
        scored.sort(key=lambda s: s.v, reverse=True)
        for i, s in enumerate(scored):
            s.rank = i
        return scored

    def save_checkpoint(self, path: str, *, meta: dict[str, Any] | None = None) -> str:
        """Write MLP (+ encoder kind) checkpoint. Fail loud on I/O errors."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        payload = {
            "format": "harness_critic_v1",
            "encoder_kind": self.encoder_kind,
            "encoder_dim": self.encoder.dim,
            "mlp": self.mlp.to_state_dict(),
            "meta": meta or {},
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        self.checkpoint_path = path
        self.cold_start = False
        return path

    def load_checkpoint(self, path: str) -> None:
        """Load MLP weights from overnight train ckpt. Fail loud if missing/bad."""
        if not os.path.isfile(path):
            raise FileNotFoundError(f"critic checkpoint not found: {path}")
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
        if payload["format"] != "harness_critic_v1":
            raise ValueError(f"unsupported critic checkpoint format: {payload['format']!r}")
        if payload["encoder_dim"] != self.encoder.dim:
            raise ValueError(
                f"encoder_dim mismatch: ckpt={payload['encoder_dim']} runtime={self.encoder.dim}"
            )
        ckpt_kind = payload["encoder_kind"]
        if ckpt_kind != self.encoder_kind:
            raise ValueError(
                f"encoder_kind mismatch: ckpt={ckpt_kind!r} runtime={self.encoder_kind!r}"
            )
        self.mlp = MlpValueHead.from_state_dict(payload["mlp"])
        self.checkpoint_path = path
        self.cold_start = False


def heuristic_components(state_text: str, tool_set: ToolSetCandidate) -> dict[str, float]:
    state_l = state_text.lower()
    tokens = set(re.findall(r"[a-z0-9_]+", state_l))
    # recency: prefer provenance that includes path / recent packing
    recency = 0.0
    if "path" in tool_set.provenance:
        recency += 0.5
    if tool_set.meta.get("includes_leaf"):
        recency += 0.5
    recency = min(1.0, recency)
    # schema: token overlap between state and tool/context names
    names = set()
    for t in tool_set.tools:
        names.update(re.findall(r"[a-z0-9_]+", t.lower()))
    for k in tool_set.context_keys:
        names.update(re.findall(r"[a-z0-9_]+", k.lower()))
    if names:
        schema = len(tokens & names) / max(1, len(names))
    else:
        schema = 0.1
    # retrieval: boost when provenance / meta says retrieval contributed
    retrieval = 0.0
    if "retrieval" in tool_set.provenance or tool_set.meta.get("n_retrieved", 0) > 0:
        retrieval = min(1.0, 0.25 + 0.15 * float(tool_set.meta.get("n_retrieved", 1)))
    if "mentions" in tool_set.provenance:
        retrieval = min(1.0, retrieval + 0.3)
    return {"recency": recency, "schema": schema, "retrieval": retrieval}


def heuristic_shortlist(
    *,
    compiled_shard_ids: list[str],
    n_retrieved: int,
    mention_kinds: list[str],
    leaf_id: str,
    available_tools: list[str] | None = None,
) -> list[ToolSetCandidate]:
    """Soft cold-start candidates: path ∪ pool/retrieval ∪ @mentions ∪ packable tools.

    ``available_tools`` must already be allowlist/registry filtered — never pass
    non-packable names. Not a hard gate — all candidates are scored and logged.
    """
    base_keys = list(compiled_shard_ids)
    tools = list(available_tools) if available_tools else []
    candidates: list[ToolSetCandidate] = [
        ToolSetCandidate(
            set_id="path_only",
            tools=[],
            provenance="path",
            context_keys=base_keys,
            meta={"includes_leaf": leaf_id in compiled_shard_ids, "n_retrieved": 0},
        ),
    ]
    if n_retrieved > 0:
        candidates.append(
            ToolSetCandidate(
                set_id="path_retrieval",
                tools=[],
                provenance="path+retrieval",
                context_keys=base_keys + [f"rag:{i}" for i in range(n_retrieved)],
                meta={
                    "includes_leaf": leaf_id in compiled_shard_ids,
                    "n_retrieved": n_retrieved,
                },
            )
        )
    if mention_kinds:
        candidates.append(
            ToolSetCandidate(
                set_id="path_mentions",
                tools=[],
                provenance="path+mentions",
                context_keys=base_keys + [f"mention:{k}" for k in mention_kinds],
                meta={
                    "includes_leaf": leaf_id in compiled_shard_ids,
                    "n_retrieved": 0,
                    "mention_kinds": mention_kinds,
                },
            )
        )
    if n_retrieved > 0 and mention_kinds:
        candidates.append(
            ToolSetCandidate(
                set_id="path_retrieval_mentions",
                tools=[],
                provenance="path+retrieval+mentions",
                context_keys=base_keys
                + [f"rag:{i}" for i in range(n_retrieved)]
                + [f"mention:{k}" for k in mention_kinds],
                meta={
                    "includes_leaf": leaf_id in compiled_shard_ids,
                    "n_retrieved": n_retrieved,
                    "mention_kinds": mention_kinds,
                },
            )
        )
    if tools:
        candidates.append(
            ToolSetCandidate(
                set_id="packable_tools",
                tools=tools,
                provenance="allowlist+registry",
                context_keys=base_keys,
                meta={
                    "includes_leaf": leaf_id in compiled_shard_ids,
                    "n_retrieved": n_retrieved,
                    "n_tools": len(tools),
                },
            )
        )
    return candidates


def get_critic() -> MiniLlmMlpCritic:
    """Process singleton. Loads DEFAULT_CHECKPOINT_PATH when present (idle swap)."""
    global _critic
    if _critic is None:
        ckpt = DEFAULT_CHECKPOINT_PATH if os.path.isfile(DEFAULT_CHECKPOINT_PATH) else None
        _critic = MiniLlmMlpCritic(checkpoint_path=ckpt)
    return _critic


def reload_critic(checkpoint_path: str | None = None) -> MiniLlmMlpCritic:
    """Replace process critic (call at idle after overnight train). Fail loud."""
    global _critic
    path = checkpoint_path if checkpoint_path is not None else DEFAULT_CHECKPOINT_PATH
    if not os.path.isfile(path):
        raise FileNotFoundError(f"cannot reload critic; checkpoint missing: {path}")
    _critic = MiniLlmMlpCritic(checkpoint_path=path)
    return _critic


# --- tiny pure-Python linear algebra (no numpy/torch required for stub) ---


class _Lcg:
    def __init__(self, seed: int) -> None:
        self.state = seed & 0xFFFFFFFF

    def random(self) -> float:
        self.state = (1664525 * self.state + 1013904223) & 0xFFFFFFFF
        return self.state / 0x100000000


def _rand_matrix(rng: _Lcg, rows: int, cols: int, scale: float) -> list[list[float]]:
    return [[(rng.random() * 2.0 - 1.0) * scale for _ in range(cols)] for _ in range(rows)]


def _dot(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError(f"dot length mismatch {len(a)} vs {len(b)}")
    return sum(x * y for x, y in zip(a, b))


def _relu(x: float) -> float:
    return x if x > 0.0 else 0.0
