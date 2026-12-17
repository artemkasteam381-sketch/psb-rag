import json
import re
from pathlib import Path

import numpy as np
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

import re
from functools import lru_cache

import pymorphy3

morph = pymorphy3.MorphAnalyzer()

# Сохраняем номера вроде 13.11 и обозначения вроде А-08/2024.
token_pattern = re.compile(
    r"\d+(?:[.,]\d+)+|[a-zа-я0-9]+(?:[-/][a-zа-я0-9]+)*"
)


@lru_cache(maxsize=100_000)
def lemmatize(token):
    # Приводим к начальной форме русские слова.
    if re.fullmatch(r"[а-я]+", token):
        return morph.parse(token)[0].normal_form.replace("ё", "е")

    return token


def tokenize(text):
    text = text.lower().replace("ё", "е")
    tokens = token_pattern.findall(text)

    return [lemmatize(token) for token in tokens]



parsed_data_dir = Path(r"C:\My_projects\psb\parsed\generation_points.jsonl")
parsed_vector = Path(r"C:\My_projects\psb\parsed\embeddings\qwen3_4b.jsonl")
def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as file:
        return [json.loads(line) for line in file if line.strip()]

rows = read_jsonl(parsed_data_dir)
embedding_rows = read_jsonl(parsed_vector)

vectors_by_id = {
    row["point_id"]: row["embedding"]
    for row in embedding_rows
}

pus = np.asarray(
    [vectors_by_id[row["point_id"]] for row in rows],
    dtype=np.float32,
)
tokenized_texts = [
    tokenize(point["reference"] + "\n" + point["text"])
    for point in rows
]

bm25 = BM25Okapi(tokenized_texts)
emdeder = SentenceTransformer("Qwen/Qwen3-Embedding-4B")

reranker_id = "Qwen/Qwen3-Reranker-8B"
device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(reranker_id, padding_side="left")
reranker = AutoModelForCausalLM.from_pretrained(reranker_id).to(device).eval()

def rrf(dense_ids, bm25_ids):
    scores = {}
    for rank, index in enumerate(dense_ids, start=1):
        scores[index] = scores.get(index, 0.0) + 0.8 / (60 + rank)

    for rank, index in enumerate(bm25_ids, start=1):
        scores[index] = scores.get(index, 0.0) + 0.2 / (60 + rank)
    return sorted(scores, key=scores.get, reverse=True)
    
    
    

def best(question):
    que_embed = emdeder.encode(question, normalize_embeddings=True)
    bm25_embed = bm25.get_scores(tokenize(question))
    bm25_ids = bm25_embed.argsort()[::-1][:30]
    rec_cos = pus @ que_embed
    cos_ids = rec_cos.argsort()[::-1][:30]

    candidate_ids = rrf(cos_ids, bm25_ids)[:30]
    prefix = (
    "<|im_start|>system\n"
    "Judge whether the Document meets the requirements based on the Query "
    'and the Instruct provided. Note that the answer can only be "yes" or "no".'
    "<|im_end|>\n<|im_start|>user\n"
    )

    instruction = (
        "Ответь yes, если этот пункт применим к ситуации из вопроса "
        "и помогает ответить хотя бы на одну его часть. "
        "Проверь, к кому относится правило, при каких условиях оно действует "
        "и в каком порядке происходят события. "
        "Ответь no, если условие пункта противоречит фактам из вопроса "
        "или пункт относится к другой ситуации."
    )
    suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    prompts = [
        (
            f"{prefix}"
            f"<Instruct>: {instruction}\n"
            f"<Query>: {question}\n"
            f"<Document>: {rows[index]["reference"] + " " + rows[index]["text"]}"
            f"{suffix}"
        )
        for index in candidate_ids
    ]

    inputs = tokenizer(
        prompts, padding=True, add_special_tokens=False, return_tensors="pt"
    ).to(device)

    no_id = tokenizer.convert_tokens_to_ids("no")
    yes_id = tokenizer.convert_tokens_to_ids("yes")

    with torch.inference_mode():
        # Логиты следующего токена для каждой пары «вопрос — чанк».
        next_token_logits = reranker(**inputs).logits[:, -1, :]

        # Оставляем два столбца: оценку "no" и оценку "yes".
        yes_no_logits = next_token_logits[:, [no_id, yes_id]]

        # Softmax по двум вариантам. Столбец 1 — оценка "yes".
        rerank_scores = yes_no_logits.float().softmax(dim=1)[:, 1].cpu().numpy()

    sources = []
    top_positions = np.argsort(-rerank_scores, kind="stable")[:8]

    for rank, position in enumerate(top_positions, start=1):
        point = rows[candidate_ids[position]]

        sources.append({
            "label": f"S{rank}",
            "text": point["text"],
            "reference": point.get("reference"),
            "point_id": point["point_id"],
            "document_id": point.get("document_id"),
            "chunk_ids": point.get("chunk_ids", []),
            "line": point.get("line"),
        })

    return {"question": question, "sources": sources}

print(best("Кто является арендодателем по договору аренды нежилого помещения № А-08/2024?"))