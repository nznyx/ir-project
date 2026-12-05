#!/usr/bin/env python3
import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


# Выбраны по nDCG@10 на train в research/01_bm25f.ipynb.
K1, B_TITLE, B_BODY, TITLE_WEIGHT = 1.15, 0.625, 0.625, 2.6


def tokens(text):
    return re.findall(r'\w+', text.lower().replace('ё', 'е').replace('\u0301', ''))


def read_queries(data_dir):
    with (data_dir / 'vkmarco-doceval-queries.tsv').open(encoding='utf-8') as f:
        return {int(q): text for q, text in (line.rstrip('\n').split('\t', 1) for line in f)}


def rank_bm25f(data_dir, rows, queries):
    terms = {q: list(dict.fromkeys(tokens(text))) for q, text in queries.items()}
    vocabulary = {word for query in terms.values() for word in query}
    wanted = defaultdict(set)
    for q, doc in zip(rows.QueryId, rows.DocumentId):
        wanted[doc].update(terms[q])

    df, docs, texts = Counter(), {}, {}
    total_lengths = np.zeros(2)
    with (data_dir / 'vkmarco-docs.tsv').open(encoding='utf-8') as f:
        for n_docs, line in enumerate(f, 1):
            doc, _, title, body = (line.rstrip('\n').split('\t', 3) + ['', '', ''])[:4]
            fields = [tokens(title), tokens(body)]
            lengths = [len(field) for field in fields]
            total_lengths += lengths
            df.update(vocabulary.intersection(set(fields[0]).union(fields[1])))
            if doc in wanted:
                counts = [Counter(t for t in field if t in wanted[doc]) for field in fields]
                docs[doc] = lengths, counts
                texts[doc] = (title + ' ' + body)[:8192]

    avg = np.maximum(total_lengths / n_docs, 1)
    idf = {w: np.log1p((n_docs - df[w] + 0.5) / (df[w] + 0.5)) for w in vocabulary}

    def score(q, doc):
        query = terms[q]
        lengths, counts = docs[doc]
        weights = np.array([idf[w] for w in query])
        combined = np.zeros(len(query))
        for b, boost, length, count, mean in zip((B_TITLE, B_BODY), (TITLE_WEIGHT, 1), lengths, counts, avg):
            tf = np.array([count[w] for w in query]) / (1 - b + b * length / mean)
            combined += boost * tf
        return (weights * (K1 + 1) * combined / (K1 + combined)).sum()

    rows['bm25f'] = [score(q, doc) for q, doc in zip(rows.QueryId, rows.DocumentId)]
    ranked = rows.sort_values(['QueryId', 'bm25f', 'ObjectId'], ascending=[True, False, True])
    ranked['Score'] = -(ranked.groupby('QueryId').cumcount() + 1)
    return ranked, texts


@torch.inference_mode()
def rerank(data_dir, ranked, queries, texts):
    local = data_dir / 'bge-reranker-v2-m3'
    model_id = local if local.is_dir() else 'BAAI/bge-reranker-v2-m3'
    revision = None if local.is_dir() else '953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e'
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    dtype = torch.float32 if device == 'cpu' else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(model_id, revision=revision, dtype=dtype)
    model.to(device).eval()

    top = ranked[ranked.Score >= -25].copy()
    logits = []
    print(f'BGE ({device}): {len(top)} пар', flush=True)
    for start in range(0, len(top), 16):
        batch = top.iloc[start:start + 16]
        inputs = tokenizer(batch.QueryId.map(queries).tolist(), batch.DocumentId.map(texts).tolist(),
                           padding=True, truncation=True, max_length=512, return_tensors='pt')
        logits.extend(model(**inputs.to(device)).logits.flatten().float().cpu().tolist())
        if (start + len(batch)) % 1024 == 0:
            print(f'BGE: {start + len(batch)}/{len(top)}', flush=True)
    if not np.isfinite(logits).all():
        raise ValueError('BGE вернул неконечный скор')
    ordered = top.assign(bge=logits).sort_values(['QueryId', 'bge', 'ObjectId'], ascending=[True, False, True])
    ranked.loc[ordered.index, 'Score'] = -(ordered.groupby('QueryId').cumcount() + 1)
    return ranked[['ObjectId', 'Score']].sort_index()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('data_dir', type=Path)
    parser.add_argument('--submission_file', type=Path, default=Path('submission.csv'))
    args = parser.parse_args()
    rows = pd.read_csv(args.data_dir / 'objects.csv')
    queries = read_queries(args.data_dir)
    print('BM25F: чтение корпуса', flush=True)
    ranked, texts = rank_bm25f(args.data_dir, rows, queries)
    submission = rerank(args.data_dir, ranked, queries, texts)
    submission.to_csv(args.submission_file, index=False)
    print(f'{args.submission_file}: {len(submission)} строк')


if __name__ == '__main__':
    main()
