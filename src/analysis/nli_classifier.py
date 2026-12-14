"""Local CPU Natural Language Inference (NLI) classifier using DeBERTa-v3-small."""

import gc
import os
from dataclasses import dataclass

import numpy as np
from sentence_transformers import CrossEncoder


class NLIModelError(Exception):
    """Raised when loading or running the local NLI model fails."""


@dataclass(frozen=True)
class NLIPrediction:
    """Result of classifying a premise-hypothesis text pair."""

    premise: str
    hypothesis: str
    label: str  # "contradiction", "entailment", or "neutral"
    contradiction_prob: float
    entailment_prob: float
    neutral_prob: float
    direction: str = "A->B"  # "A->B" or "B->A"
    bidirectional_agreement: bool = True


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Compute numerically stable softmax probabilities across the last axis."""
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


class LocalNLIClassifier:
    """Lazy-loaded offline CPU NLI classifier wrapping cross-encoder/nli-deberta-v3-small."""

    def __init__(
        self,
        model_id: str = "cross-encoder/nli-deberta-v3-small",
        device: str = "cpu",
        batch_size: int = 8,
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.batch_size = batch_size
        self._model: CrossEncoder | None = None
        self._label_map: dict[int, str] | None = None

    @property
    def is_loaded(self) -> bool:
        """Return True when the NLI weights are currently loaded in RAM."""
        return self._model is not None

    @property
    def label_map(self) -> dict[int, str]:
        """Return the verified id2label mapping read from the model config."""
        self._ensure_loaded()
        assert self._label_map is not None
        return dict(self._label_map)

    def _ensure_loaded(self) -> CrossEncoder:
        """Load the cached NLI model strictly offline on CPU when first needed."""
        if self._model is None:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
            try:
                model = CrossEncoder(
                    self.model_id,
                    device=self.device,
                    local_files_only=True,
                )
            except MemoryError as exc:
                raise NLIModelError(
                    f"Insufficient RAM to load local NLI model '{self.model_id}'."
                ) from exc
            except Exception as exc:
                raise NLIModelError(
                    f"Failed to load local NLI model '{self.model_id}': {exc}"
                ) from exc

            raw_id2label = getattr(model.model.config, "id2label", None)
            if not raw_id2label:
                raise NLIModelError(
                    f"NLI model '{self.model_id}' does not expose id2label in its config."
                )

            parsed_map = {int(idx): str(lbl).lower().strip() for idx, lbl in raw_id2label.items()}
            required = {"contradiction", "entailment", "neutral"}
            if not required.issubset(set(parsed_map.values())):
                raise NLIModelError(
                    f"Unexpected NLI label mapping {parsed_map}; expected {sorted(required)}."
                )

            self._model = model
            self._label_map = parsed_map
        return self._model

    def predict_pairs(self, pairs: list[tuple[str, str]]) -> list[NLIPrediction]:
        """Classify a batch of (premise, hypothesis) pairs on CPU."""
        if not pairs:
            return []

        cleaned_pairs: list[tuple[str, str]] = []
        for premise, hypothesis in pairs:
            p = (premise or "").strip()
            h = (hypothesis or "").strip()
            if not p or not h:
                raise ValueError("Both premise and hypothesis must be non-empty strings.")
            cleaned_pairs.append((p, h))

        model = self._ensure_loaded()
        assert self._label_map is not None

        try:
            raw_logits = model.predict(
                cleaned_pairs,
                batch_size=self.batch_size,
                show_progress_bar=False,
            )
        except MemoryError as exc:
            raise NLIModelError("Insufficient RAM while running NLI inference.") from exc
        except Exception as exc:
            raise NLIModelError(f"NLI inference failed: {exc}") from exc

        logits_arr = np.asarray(raw_logits, dtype=np.float64)
        if logits_arr.ndim == 1:
            logits_arr = logits_arr.reshape(1, -1)
        probs_arr = _softmax(logits_arr)

        results: list[NLIPrediction] = []
        for (premise, hypothesis), probs in zip(cleaned_pairs, probs_arr):
            prob_by_label = {
                self._label_map[idx]: float(probs[idx]) for idx in range(len(probs))
            }
            best_idx = int(np.argmax(probs))
            best_label = self._label_map[best_idx]
            results.append(
                NLIPrediction(
                    premise=premise,
                    hypothesis=hypothesis,
                    label=best_label,
                    contradiction_prob=prob_by_label.get("contradiction", 0.0),
                    entailment_prob=prob_by_label.get("entailment", 0.0),
                    neutral_prob=prob_by_label.get("neutral", 0.0),
                )
            )
        return results

    def predict_pair(self, premise: str, hypothesis: str) -> NLIPrediction:
        """Classify a single (premise, hypothesis) pair."""
        return self.predict_pairs([(premise, hypothesis)])[0]

    def select_bidirectional_result(
        self,
        forward: NLIPrediction,
        backward: NLIPrediction,
    ) -> NLIPrediction:
        """Combine A->B and B->A NLI predictions by selecting the decisive direction.

        If either direction detects a contradiction, the direction with higher
        contradiction probability is selected so asymmetric conflicts are caught
        while keeping probabilities from a single coherent distribution.
        """
        if forward.label == "contradiction" or backward.label == "contradiction":
            chosen = (
                forward
                if forward.contradiction_prob >= backward.contradiction_prob
                else backward
            )
            direction = "A->B" if chosen is forward else "B->A"
        elif forward.label == "entailment" or backward.label == "entailment":
            chosen = (
                forward
                if forward.entailment_prob >= backward.entailment_prob
                else backward
            )
            direction = "A->B" if chosen is forward else "B->A"
        else:
            chosen = (
                forward
                if forward.contradiction_prob >= backward.contradiction_prob
                else backward
            )
            direction = "A->B" if chosen is forward else "B->A"

        both_agree = forward.label == backward.label
        return NLIPrediction(
            premise=chosen.premise,
            hypothesis=chosen.hypothesis,
            label=chosen.label,
            contradiction_prob=chosen.contradiction_prob,
            entailment_prob=chosen.entailment_prob,
            neutral_prob=chosen.neutral_prob,
            direction=direction,
            bidirectional_agreement=both_agree,
        )

    def predict_bidirectional(self, text_a: str, text_b: str) -> NLIPrediction:
        """Run both (text_a -> text_b) and (text_b -> text_a) and return decisive result."""
        preds = self.predict_pairs([(text_a, text_b), (text_b, text_a)])
        return self.select_bidirectional_result(preds[0], preds[1])

    def unload(self) -> None:
        """Release the NLI model weights from CPU RAM."""
        if self._model is not None:
            self._model = None
            self._label_map = None
            gc.collect()
