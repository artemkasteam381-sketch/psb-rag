"""BM25 + dense -> взвешенный RRF -> Qwen yes/no reranker из поиска друга."""

from copy import deepcopy
from functools import lru_cache
import math
import re
import sys
from threading import RLock
from time import perf_counter

import numpy as np

from search.catalog import read_jsonl


EMBEDDERS = {
    "qwen3_4b": ("Qwen/Qwen3-Embedding-4B", 2560),
    "qwen3_06b": ("Qwen/Qwen3-Embedding-0.6B", 1024),
    "bge_m3": ("BAAI/bge-m3", 1024),
}
QUERY_PROMPT = (
    "Instruct: Given a question about a legal or internal document, "
    "retrieve the most relevant passage that contains information "
    "needed to answer the question.\nQuery: "
)
RERANK_INSTRUCTION = (
    "Ответь yes, если этот пункт применим к ситуации из вопроса "
    "и помогает ответить хотя бы на одну его часть. "
    "Проверь, к кому относится правило, при каких условиях оно действует "
    "и в каком порядке происходят события. "
    "Ответь no, если условие пункта противоречит фактам из вопроса "
    "или пункт относится к другой ситуации."
)
PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query "
    'and the Instruct provided. Note that the answer can only be "yes" or "no".'
    "<|im_end|>\n<|im_start|>user\n"
)
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
TOKEN_PATTERN = re.compile(r"\d+(?:[.,]\d+)+|[a-zа-я0-9]+(?:[-/][a-zа-я0-9]+)*")


class RussianTokenizer:
    def __init__(self):
        import pymorphy3
        self.morph = pymorphy3.MorphAnalyzer()

    @lru_cache(maxsize=100_000)
    def lemma(self, token):
        if re.fullmatch(r"[а-я]+", token):
            return self.morph.parse(token)[0].normal_form.replace("ё", "е")
        return token

    def __call__(self, text):
        tokens = TOKEN_PATTERN.findall(text.lower().replace("ё", "е"))
        return [self.lemma(token) for token in tokens]


def normalize(vectors):
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError("Нужна конечная двумерная матрица эмбеддингов.")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError("Обнаружен нулевой эмбеддинг.")
    return matrix / norms


def load_vectors(catalog, name):
    model_id, dimension = EMBEDDERS[name]
    rows = read_jsonl(catalog.repository / "parsed/embeddings" / (name + ".jsonl"))
    by_id = {}
    for row in rows:
        identifier = row.get("point_id")
        if identifier in by_id or identifier not in catalog.by_point:
            raise ValueError("Повтор или неизвестный point ID в эмбеддингах.")
        if row.get("chunk_ids") != catalog.by_point[identifier]["chunk_ids"]:
            raise ValueError("Эмбеддинг связан с другими исходными чанками. " + identifier)
        by_id[identifier] = row["embedding"]
    if set(by_id) != set(catalog.by_point):
        raise ValueError("Набор эмбеддингов не совпадает с generation_points.jsonl.")
    matrix = normalize([by_id[point["point_id"]] for point in catalog.points])
    if matrix.shape[1] != dimension:
        raise ValueError(f"Эмбеддинги {model_id} должны иметь размерность {dimension}.")
    return matrix


def rrf(dense_ids, bm25_ids, *, dense_weight=0.8, bm25_weight=0.2, rank_constant=60):
    scores = {}
    for ranking, weight in ((dense_ids, dense_weight), (bm25_ids, bm25_weight)):
        for rank, index in enumerate(ranking, 1):
            index = int(index)
            scores[index] = scores.get(index, 0.0) + weight / (rank_constant + rank)
    return sorted(scores, key=scores.get, reverse=True), scores


def torch_dtype(torch, name, device):
    if name == "auto":
        return torch.float16 if device.startswith("cuda") else torch.float32
    return getattr(torch, name)


class QueryEncoder:
    def __init__(self, config):
        import torch
        from sentence_transformers import SentenceTransformer
        self.name = config["embedding"]
        model_id = EMBEDDERS[self.name][0]
        print("Загрузка эмбеддера", model_id, "на", config["embedding_device"], file=sys.stderr, flush=True)
        self.model = SentenceTransformer(
            config.get("embedding_path") or model_id, device=config["embedding_device"],
            local_files_only=config["local_files_only"],
            model_kwargs={"torch_dtype": torch_dtype(torch, config["dtype"], config["embedding_device"])})
        self.model.max_seq_length = config["embedding_max_tokens"]
        self.model.eval()

    def __call__(self, question):
        if len(self.model.tokenizer.encode(question, add_special_tokens=False)) > self.model.max_seq_length - 100:
            raise ValueError("Поисковый вопрос превышает лимит эмбеддера.")
        # Тот же query prompt использовался в оценке друга. Документные векторы уже готовы.
        prompt = "" if self.name == "bge_m3" else QUERY_PROMPT
        return self.model.encode(question, prompt=prompt, normalize_embeddings=True, show_progress_bar=False)


class QwenReranker:
    def __init__(self, config):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.config, self.torch = config, torch
        model_id = config.get("reranker_path") or config["reranker"]
        print("Загрузка реранкера", model_id, "на", config["reranker_device"], file=sys.stderr, flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left", local_files_only=config["local_files_only"])
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch_dtype(torch, config["dtype"], config["reranker_device"]),
            local_files_only=config["local_files_only"], low_cpu_mem_usage=True).to(config["reranker_device"]).eval()
        self.prefix = self.tokenizer.encode(PREFIX, add_special_tokens=False)
        self.suffix = self.tokenizer.encode(SUFFIX, add_special_tokens=False)
        self.no = self.tokenizer.convert_tokens_to_ids("no")
        self.yes = self.tokenizer.convert_tokens_to_ids("yes")
        if self.no == self.yes or self.no is None or self.yes is None:
            raise ValueError("Токенизатор реранкера не поддерживает yes/no.")

    def __call__(self, question, points):
        scores, truncated = [], []
        maximum = self.config["reranker_max_tokens"]
        budget = maximum - len(self.prefix) - len(self.suffix)
        for start in range(0, len(points), self.config["reranker_batch_size"]):
            batch = points[start:start + self.config["reranker_batch_size"]]
            sequences = []
            for point in batch:
                body = f"<Instruct>: {RERANK_INSTRUCTION}\n<Query>: {question}\n<Document>: {point['reference']} {point['text']}"
                tokens = self.tokenizer.encode(body, add_special_tokens=False)
                if len(tokens) > budget:
                    truncated.append(point["point_id"])
                sequences.append(self.prefix + tokens[:budget] + self.suffix)
            inputs = self.tokenizer.pad({"input_ids": sequences}, padding=True, return_tensors="pt")
            inputs = {key: value.to(self.model.device) for key, value in inputs.items()}
            with self.torch.inference_mode():
                logits = self.model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1, :]
                values = logits[:, [self.no, self.yes]].float().softmax(dim=1)[:, 1]
            scores.extend(values.cpu().tolist())
        return scores, truncated


class SearchEngine:
    def __init__(self, catalog, config, *, encoder=None, reranker=None):
        self.catalog, self.config = catalog, config
        self.encoder, self.reranker = encoder, reranker
        self.tokenizer = self.bm25 = None
        self.matrix = load_vectors(catalog, config["embedding"]) if config["mode"] == "hybrid" else None
        self.lock = RLock()

    def warmup(self):
        with self.lock:
            if self.bm25 is None:
                from rank_bm25 import BM25Okapi
                self.tokenizer = RussianTokenizer()
                self.bm25 = BM25Okapi([self.tokenizer(p["reference"] + "\n" + p["text"]) for p in self.catalog.points])
            if self.config["mode"] == "hybrid" and self.encoder is None:
                self.encoder = QueryEncoder(self.config)
            if self.config["reranker"] and self.reranker is None:
                self.reranker = QwenReranker(self.config)

    @lru_cache(maxsize=64)
    def _search(self, question, top_k):
        started = perf_counter()
        absence = self.catalog.missing_contract(question)
        if absence is not None:
            # Отсутствующий договор нельзя заменять ближайшим по смыслу.
            return {"question": question, "sources": [], "retrieval": {
                "mode": "contract_catalog", "candidate_count": 0, "contract_lookup": absence}}
        self.warmup()
        bm25_scores = self.bm25.get_scores(self.tokenizer(question))
        # При пустом лексическом совпадении произвольные нулевые результаты не добавляются.
        lexical = [int(i) for i in np.argsort(-bm25_scores, kind="stable") if bm25_scores[i] > 0]
        count = self.config["candidates"]
        dense_scores = None
        fusion_scores = {}
        if self.config["mode"] == "hybrid":
            vector = normalize([self.encoder(question)])[0]
            if vector.shape[0] != self.matrix.shape[1]:
                raise ValueError("Размерность эмбеддинга вопроса отличается от готовых векторов.")
            dense_scores = self.matrix @ vector
            dense = np.argsort(-dense_scores, kind="stable")[:count]
            ranking, fusion_scores = rrf(dense, lexical[:count], dense_weight=self.config["dense_weight"],
                                         bm25_weight=self.config["bm25_weight"], rank_constant=self.config["rrf_k"])
            ranking = ranking[:count]
        else:
            ranking = lexical[:count]
        rerank_scores, truncated = {}, []
        if self.reranker is not None and ranking:
            values, truncated = self.reranker(question, [self.catalog.points[i] for i in ranking])
            if len(values) != len(ranking) or not all(math.isfinite(v) for v in values):
                raise ValueError("Реранкер вернул неверные оценки.")
            rerank_scores = dict(zip(ranking, values))
            ranking.sort(key=rerank_scores.get, reverse=True)
        scope = self.catalog.scoped_documents(question)
        selected = ranking[:top_k]
        if scope is not None:
            # Сохраняем границу исходного top_k. Слабые совпадения из хвоста
            # выдачи не должны менять контекст после исключения чужих договоров.
            selected = [i for i in selected if self.catalog.points[i]["document_id"] in scope]
        sources = []
        for rank, index in enumerate(selected, 1):
            point = self.catalog.points[index]
            sources.append(dict(point, label=f"S{rank}", scores={
                "bm25": float(bm25_scores[index]),
                "dense": float(dense_scores[index]) if dense_scores is not None else None,
                "rrf": fusion_scores.get(index), "reranker": rerank_scores.get(index)}))
        return {"question": question, "sources": sources, "retrieval": {
            "mode": self.config["mode"], "embedding": self.config["embedding"] if self.matrix is not None else None,
            "reranker": self.config["reranker"], "candidate_count": len(ranking),
            "ranking_truncated_point_ids": truncated, "elapsed_seconds": round(perf_counter() - started, 4)}}

    def best(self, question, top_k=8):
        if not isinstance(question, str) or not question.strip() or len(question) > 12000:
            raise ValueError("Нужен непустой вопрос длиной до 12000 символов.")
        if type(top_k) is not int or not 1 <= top_k <= 30:
            raise ValueError("top_k должен быть целым числом от 1 до 30.")
        with self.lock:
            started = perf_counter()
            hits_before = self._search.cache_info().hits
            result = deepcopy(self._search(question.strip(), top_k))
            result["retrieval"]["cache_hit"] = self._search.cache_info().hits > hits_before
            result["retrieval"]["elapsed_seconds"] = round(perf_counter() - started, 4)
            return result
