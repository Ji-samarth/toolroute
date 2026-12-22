"""Optional offline semantic comparison. Run before study.py --test."""
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer
from time import perf_counter

model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                            device="cpu", local_files_only=True)
texts = Path("requests.txt").read_text().strip().replace("|", "\n").splitlines()
queries = [row.split("\t")[1] for row in Path("challenge.tsv").read_text().splitlines()]
bank = model.encode(texts, normalize_embeddings=True)
times, indices = [], []
for q in queries:
    start = perf_counter()
    indices.append(int((bank @ model.encode(q, normalize_embeddings=True)).argmax()))
    times.append(1000 * (perf_counter() - start))
np.savez("data/semantic.npz", indices=indices, times=times)
