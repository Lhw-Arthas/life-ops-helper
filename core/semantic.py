"""Offline CPU semantic embeddings and a pickle-free local vector index."""
from __future__ import annotations

import os
import tempfile
from typing import Iterable, Mapping, Sequence


class SemanticEngine:
    """Lazy ONNX Runtime wrapper; model/dependency failures degrade to unavailable."""

    def __init__(self, model_dir: str):
        self.model_dir = os.path.abspath(model_dir)
        self.model_path = os.path.join(self.model_dir, "model_quantized.onnx")
        self.tokenizer_path = os.path.join(self.model_dir, "tokenizer.json")
        self.session = None
        self.tokenizer = None
        self._np = None
        self._available = False
        self.error = ""
        self.dimension = 0
        self.input_names = set()
        try:
            if not os.path.isfile(self.model_path) or not os.path.isfile(self.tokenizer_path):
                raise FileNotFoundError("ONNX 模型或 tokenizer.json 缺失")
            import numpy as np
            import onnxruntime as ort
            from tokenizers import Tokenizer

            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            options.inter_op_num_threads = 1
            options.log_severity_level = 3
            options.log_verbosity_level = 0
            self.session = ort.InferenceSession(
                self.model_path,
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
            self.input_names = {item.name for item in self.session.get_inputs()}
            self.tokenizer = Tokenizer.from_file(self.tokenizer_path)
            self.tokenizer.enable_truncation(max_length=256)
            pad_id = self.tokenizer.token_to_id("[PAD]")
            self.tokenizer.enable_padding(pad_id=0 if pad_id is None else pad_id, pad_token="[PAD]")
            self._np = np
            output_shape = self.session.get_outputs()[0].shape
            if output_shape and isinstance(output_shape[-1], int):
                self.dimension = output_shape[-1]
            self._available = True
        except Exception as exc:
            self.session = None
            self.tokenizer = None
            self._np = None
            self._available = False
            self.error = str(exc)

    def is_available(self) -> bool:
        return self._available and self.session is not None and self.tokenizer is not None

    def encode(self, texts: Sequence[str]) -> "np.ndarray":
        """Encode text batches with attention-mask Mean Pooling and L2 normalization."""
        if not self.is_available():
            try:
                import numpy as np
                return np.empty((0, 0), dtype=np.float32)
            except Exception:
                return None
        np = self._np
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        encodings = self.tokenizer.encode_batch([str(text or "") for text in texts])
        input_ids = np.asarray([item.ids for item in encodings], dtype=np.int64)
        attention_mask = np.asarray([item.attention_mask for item in encodings], dtype=np.int64)
        model_inputs = {"input_ids": input_ids}
        if "attention_mask" in self.input_names:
            model_inputs["attention_mask"] = attention_mask
        if "token_type_ids" in self.input_names:
            model_inputs["token_type_ids"] = np.asarray([item.type_ids for item in encodings], dtype=np.int64)
        outputs = self.session.run(None, model_inputs)
        token_embeddings = np.asarray(outputs[0], dtype=np.float32)
        if token_embeddings.ndim == 2:
            pooled = token_embeddings
        elif token_embeddings.ndim == 3:
            mask = attention_mask.astype(np.float32)[..., None]
            pooled = (token_embeddings * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1e-9)
        else:
            raise RuntimeError("ONNX 模型输出维度不符合预期：{}".format(token_embeddings.shape))
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        return (pooled / np.maximum(norms, 1e-12)).astype(np.float32)

    @staticmethod
    def empty_index() -> dict:
        return {"tickets": [], "texts": [], "titles": [], "descriptions": [], "opinions": [],
                "vectors": []}

    def load_index(self, path: str) -> dict:
        if not os.path.isfile(path):
            return self.empty_index()
        try:
            import numpy as np
            with np.load(path, allow_pickle=False) as data:
                return {
                    "tickets": data["tickets"].astype(str).tolist(),
                    "texts": data["texts"].astype(str).tolist(),
                    "titles": data["titles"].astype(str).tolist(),
                    "descriptions": data["descriptions"].astype(str).tolist(),
                    "opinions": data["opinions"].astype(str).tolist(),
                    "vectors": np.asarray(data["vectors"], dtype=np.float32),
                }
        except Exception:
            return self.empty_index()

    def save_index(self, index: Mapping[str, object], path: str) -> None:
        import numpy as np
        directory = os.path.dirname(os.path.abspath(path))
        os.makedirs(directory, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix="semantic-", suffix=".npz", dir=directory)
        os.close(fd)
        try:
            with open(temporary, "wb") as stream:
                np.savez_compressed(
                    stream,
                    tickets=np.asarray(index.get("tickets", []), dtype=str),
                    texts=np.asarray(index.get("texts", []), dtype=str),
                    titles=np.asarray(index.get("titles", []), dtype=str),
                    descriptions=np.asarray(index.get("descriptions", []), dtype=str),
                    opinions=np.asarray(index.get("opinions", []), dtype=str),
                    vectors=np.asarray(index.get("vectors", np.empty((0, 0))), dtype=np.float32),
                )
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.remove(temporary)

    def build_index(self, records: Iterable[Mapping[str, object]], path: str, incremental: bool = False) -> dict:
        """Build/extend an index; changed ticket text is re-encoded."""
        if not self.is_available():
            return self.empty_index()
        rows = {}
        for record in records:
            ticket = str(record.get("运维号", "")).strip()
            if not ticket:
                continue
            rows[ticket] = {
                "ticket": ticket,
                "text": "{} {}".format(record.get("标题", ""), record.get("详述", "")),
                "title": str(record.get("标题", "")),
                "description": str(record.get("详述", "")),
                "opinion": str(record.get("日志意见", "")),
            }
        previous = self.load_index(path) if incremental else self.empty_index()
        old_by_ticket = {}
        old_vectors = previous["vectors"]
        for index, ticket in enumerate(previous["tickets"]):
            if index < len(old_vectors):
                old_by_ticket[ticket] = (previous["texts"][index], old_vectors[index])
                rows.setdefault(ticket, {
                    "ticket": ticket,
                    "text": previous["texts"][index],
                    "title": previous["titles"][index],
                    "description": previous["descriptions"][index],
                    "opinion": previous["opinions"][index],
                })
        pending = []
        retained_vectors = {}
        for ticket, row in rows.items():
            old = old_by_ticket.get(ticket)
            if old and old[0] == row["text"]:
                retained_vectors[ticket] = old[1]
            else:
                pending.append(row)
        vectors_by_ticket = dict(retained_vectors)
        for start in range(0, len(pending), 32):
            batch = pending[start:start + 32]
            encoded = self.encode([row["text"] for row in batch])
            if encoded is None:
                continue
            for row, vector in zip(batch, encoded):
                vectors_by_ticket[row["ticket"]] = vector
        ordered = [rows[ticket] for ticket in rows if ticket in vectors_by_ticket]
        dimension = self.dimension or (len(next(iter(vectors_by_ticket.values()))) if vectors_by_ticket else 0)
        matrix = (self._np.stack([vectors_by_ticket[row["ticket"]] for row in ordered]).astype(self._np.float32)
                  if ordered else self._np.empty((0, dimension), dtype=self._np.float32))
        index = {
            "tickets": [row["ticket"] for row in ordered],
            "texts": [row["text"] for row in ordered],
            "titles": [row["title"] for row in ordered],
            "descriptions": [row["description"] for row in ordered],
            "opinions": [row["opinion"] for row in ordered],
            "vectors": matrix,
        }
        self.save_index(index, path)
        return index
