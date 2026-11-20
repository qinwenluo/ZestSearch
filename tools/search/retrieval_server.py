import json
import os
import warnings
from typing import List, Dict, Optional
import argparse
import faulthandler
import logging
import sys

_startup_diagnostics = os.environ.get("RETRIEVER_STARTUP_DIAGNOSTICS") == "1"
_startup_logger = logging.getLogger("ags.retriever.startup")
_startup_logger.disabled = not _startup_diagnostics
if _startup_diagnostics:
    _startup_handler = logging.StreamHandler()
    _startup_handler.setFormatter(logging.Formatter(
        "%(asctime)s %(levelname)s %(filename)s:%(lineno)d %(message)s"
    ))
    _startup_logger.addHandler(_startup_handler)
    _startup_logger.setLevel(logging.INFO)
    _startup_logger.propagate = False
    faulthandler.enable()
    _startup_logger.info("Process started: pid=%s python=%s CUDA_VISIBLE_DEVICES=%s",
                         os.getpid(), sys.executable, os.environ.get("CUDA_VISIBLE_DEVICES"))
    _startup_stack_interval = float(os.environ.get("RETRIEVER_STARTUP_STACK_INTERVAL", "60"))
    if _startup_stack_interval > 0:
        _startup_logger.info("Printing startup stack every %ss until initialization completes; "
                             "the stack's Timeout heading is a diagnostic timer, not a process error.",
                             _startup_stack_interval)
        faulthandler.dump_traceback_later(_startup_stack_interval, repeat=True)

_startup_logger.info("Loading dependency: faiss")
import faiss
_startup_logger.info("Loaded faiss; loading torch")
import torch
_startup_logger.info("Loaded torch; loading numpy")
import numpy as np
_startup_logger.info("Loaded numpy; loading transformers")
from transformers import AutoConfig, AutoTokenizer, AutoModel
_startup_logger.info("Loaded transformers; loading datasets")
import datasets
_startup_logger.info("Loaded datasets; loading HTTP dependencies")

import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
_startup_logger.info("Dependencies loaded")

def load_corpus(corpus_path: str):
    corpus = datasets.load_dataset(
        'json', 
        data_files=corpus_path,
        split="train",
        num_proc=4
    )
    return corpus

def read_jsonl(file_path):
    data = []
    with open(file_path, "r") as f:
        for line in f:
            data.append(json.loads(line))
    return data

def load_docs(corpus, doc_idxs):
    results = [corpus[int(idx)] for idx in doc_idxs]
    return results

def load_model(model_path: str, use_fp16: bool = False):
    _startup_logger.info("Loading encoder config: %s", model_path)
    model_config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    _startup_logger.info("Loading encoder weights: %s", model_path)
    model = AutoModel.from_pretrained(model_path, trust_remote_code=True)
    model.eval()
    _startup_logger.info("Moving encoder to CUDA")
    model.cuda()
    if use_fp16: 
        model = model.half()
    _startup_logger.info("Loading tokenizer: %s", model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True, trust_remote_code=True)
    _startup_logger.info("Encoder and tokenizer loaded")
    return model, tokenizer

def pooling(
    pooler_output,
    last_hidden_state,
    attention_mask = None,
    pooling_method = "mean"
):
    if pooling_method == "mean":
        last_hidden = last_hidden_state.masked_fill(~attention_mask[..., None].bool(), 0.0)
        return last_hidden.sum(dim=1) / attention_mask.sum(dim=1)[..., None]
    elif pooling_method == "cls":
        return last_hidden_state[:, 0]
    elif pooling_method == "pooler":
        return pooler_output
    else:
        raise NotImplementedError("Pooling method not implemented!")

class Encoder:
    def __init__(self, model_name, model_path, pooling_method, max_length, use_fp16):
        self.model_name = model_name
        self.model_path = model_path
        self.pooling_method = pooling_method
        self.max_length = max_length
        self.use_fp16 = use_fp16

        self.model, self.tokenizer = load_model(model_path=model_path, use_fp16=use_fp16)
        self.model.eval()

    @torch.no_grad()
    def encode(self, query_list: List[str], is_query=True) -> np.ndarray:
        # processing query for different encoders
        if isinstance(query_list, str):
            query_list = [query_list]

        if "e5" in self.model_name.lower():
            if is_query:
                query_list = [f"query: {query}" for query in query_list]
            else:
                query_list = [f"passage: {query}" for query in query_list]

        if "bge" in self.model_name.lower():
            if is_query:
                query_list = [f"Represent this sentence for searching relevant passages: {query}" for query in query_list]

        inputs = self.tokenizer(query_list,
                                max_length=self.max_length,
                                padding=True,
                                truncation=True,
                                return_tensors="pt"
                                )
        inputs = {k: v.cuda() for k, v in inputs.items()}

        if "T5" in type(self.model).__name__:
            # T5-based retrieval model
            decoder_input_ids = torch.zeros(
                (inputs['input_ids'].shape[0], 1), dtype=torch.long
            ).to(inputs['input_ids'].device)
            output = self.model(
                **inputs, decoder_input_ids=decoder_input_ids, return_dict=True
            )
            query_emb = output.last_hidden_state[:, 0, :]
        else:
            output = self.model(**inputs, return_dict=True)
            query_emb = pooling(output.pooler_output,
                                output.last_hidden_state,
                                inputs['attention_mask'],
                                self.pooling_method)
            if "dpr" not in self.model_name.lower():
                query_emb = torch.nn.functional.normalize(query_emb, dim=-1)

        query_emb = query_emb.detach().cpu().numpy()
        query_emb = query_emb.astype(np.float32, order="C")
        
        del inputs, output

        return query_emb

class BaseRetriever:
    def __init__(self, config):
        self.config = config
        self.retrieval_method = config.retrieval_method
        self.topk = config.retrieval_topk
        
        self.index_path = config.index_path
        self.corpus_path = config.corpus_path

    def _search(self, query: str, num: int, return_score: bool):
        raise NotImplementedError

    def _batch_search(self, query_list: List[str], num: int, return_score: bool):
        raise NotImplementedError

    def search(self, query: str, num: int = None, return_score: bool = False):
        return self._search(query, num, return_score)
    
    def batch_search(self, query_list: List[str], num: int = None, return_score: bool = False):
        return self._batch_search(query_list, num, return_score)

class BM25Retriever(BaseRetriever):
    def __init__(self, config):
        super().__init__(config)
        from pyserini.search.lucene import LuceneSearcher
        self.searcher = LuceneSearcher(self.index_path)
        self.contain_doc = self._check_contain_doc()
        if not self.contain_doc:
            self.corpus = load_corpus(self.corpus_path)
        self.max_process_num = 8
    
    def _check_contain_doc(self):
        return self.searcher.doc(0).raw() is not None

    def _search(self, query: str, num: int = None, return_score: bool = False):
        if num is None:
            num = self.topk
        hits = self.searcher.search(query, num)
        if len(hits) < 1:
            if return_score:
                return [], []
            else:
                return []
        scores = [hit.score for hit in hits]
        if len(hits) < num:
            warnings.warn('Not enough documents retrieved!')
        else:
            hits = hits[:num]

        if self.contain_doc:
            all_contents = [
                json.loads(self.searcher.doc(hit.docid).raw())['contents'] 
                for hit in hits
            ]
            results = [
                {
                    'title': content.split("\n")[0].strip("\""),
                    'text': "\n".join(content.split("\n")[1:]),
                    'contents': content
                } 
                for content in all_contents
            ]
        else:
            results = load_docs(self.corpus, [hit.docid for hit in hits])

        if return_score:
            return results, scores
        else:
            return results

    def _batch_search(self, query_list: List[str], num: int = None, return_score: bool = False):
        results = []
        scores = []
        for query in query_list:
            item_result, item_score = self._search(query, num, True)
            results.append(item_result)
            scores.append(item_score)
        if return_score:
            return results, scores
        else:
            return results

class DenseRetriever(BaseRetriever):
    def __init__(self, config):
        super().__init__(config)
        _startup_logger.info("Reading FAISS index: %s", self.index_path)
        self.index = faiss.read_index(self.index_path)
        _startup_logger.info("FAISS index loaded")
        if config.faiss_gpu:
            _startup_logger.info("Copying FAISS index to GPUs")
            co = faiss.GpuMultipleClonerOptions()
            co.useFloat16 = True
            co.shard = True
            self.index = faiss.index_cpu_to_all_gpus(self.index, co=co)
            _startup_logger.info("FAISS index copied to GPUs")

        _startup_logger.info("Loading corpus: %s", self.corpus_path)
        self.corpus = load_corpus(self.corpus_path)
        _startup_logger.info("Corpus loaded; initializing encoder")
        self.encoder = Encoder(
            model_name = self.retrieval_method,
            model_path = config.retrieval_model_path,
            pooling_method = config.retrieval_pooling_method,
            max_length = config.retrieval_query_max_length,
            use_fp16 = config.retrieval_use_fp16
        )
        self.topk = config.retrieval_topk
        self.batch_size = config.retrieval_batch_size
        _startup_logger.info("Dense retriever initialized")

    def _search(self, query: str, num: int = None, return_score: bool = False):
        if num is None:
            num = self.topk
        query_emb = self.encoder.encode(query)
        scores, idxs = self.index.search(query_emb, k=num)
        idxs = idxs[0]
        scores = scores[0]
        results = load_docs(self.corpus, idxs)
        if return_score:
            return results, scores.tolist()
        else:
            return results

    def _batch_search(self, query_list: List[str], num: int = None, return_score: bool = False):
        if isinstance(query_list, str):
            query_list = [query_list]
        if num is None:
            num = self.topk
        
        results = []
        scores = []
        query_count = len(query_list)
        # Use the minimum number of batches under the cap, then spread the
        # remainder across them: 129 queries with a cap of 64 -> 43, 43, 43.
        batch_count = (query_count + self.batch_size - 1) // self.batch_size
        base_size, remainder = divmod(query_count, batch_count) if batch_count else (0, 0)
        start_idx = 0
        for batch_index in range(batch_count):
            stop_idx = start_idx + base_size + (1 if batch_index < remainder else 0)
            query_batch = query_list[start_idx:stop_idx]
            start_idx = stop_idx
            batch_emb = self.encoder.encode(query_batch)
            batch_scores, batch_idxs = self.index.search(batch_emb, k=num)
            batch_scores = batch_scores.tolist()
            batch_idxs = batch_idxs.tolist()

            # load_docs is not vectorized, but is a python list approach
            flat_idxs = sum(batch_idxs, [])
            batch_results = load_docs(self.corpus, flat_idxs)
            # chunk them back
            batch_results = [batch_results[i*num : (i+1)*num] for i in range(len(batch_idxs))]
            
            results.extend(batch_results)
            scores.extend(batch_scores)
            
            del batch_emb, batch_scores, batch_idxs, query_batch, flat_idxs, batch_results
            
        if return_score:
            return results, scores
        else:
            return results

def get_retriever(config):
    if config.retrieval_method == "bm25":
        return BM25Retriever(config)
    else:
        return DenseRetriever(config)


#####################################
# FastAPI server below
#####################################

class Config:
    """
    Minimal config class (simulating your argparse) 
    Replace this with your real arguments or load them dynamically.
    """
    def __init__(
        self, 
        retrieval_method: str = "bm25", 
        retrieval_topk: int = 10,
        index_path: str = "./index/bm25",
        corpus_path: str = "./data/corpus.jsonl",
        dataset_path: str = "./data",
        data_split: str = "train",
        faiss_gpu: bool = True,
        retrieval_model_path: str = "./model",
        retrieval_pooling_method: str = "mean",
        retrieval_query_max_length: int = 256,
        retrieval_use_fp16: bool = False,
        retrieval_batch_size: int = 64
    ):
        self.retrieval_method = retrieval_method
        self.retrieval_topk = retrieval_topk
        self.index_path = index_path
        self.corpus_path = corpus_path
        self.dataset_path = dataset_path
        self.data_split = data_split
        self.faiss_gpu = faiss_gpu
        self.retrieval_model_path = retrieval_model_path
        self.retrieval_pooling_method = retrieval_pooling_method
        self.retrieval_query_max_length = retrieval_query_max_length
        self.retrieval_use_fp16 = retrieval_use_fp16
        self.retrieval_batch_size = retrieval_batch_size


class QueryRequest(BaseModel):
    queries: List[str]
    topk: Optional[int] = None
    return_scores: bool = False


app = FastAPI()

@app.post("/retrieve")
def retrieve_endpoint(request: QueryRequest):
    """
    Endpoint that accepts queries and performs retrieval.
    Input format:
    {
      "queries": ["What is Python?", "Tell me about neural networks."],
      "topk": 3,
      "return_scores": true
    }
    """
    if not request.topk:
        request.topk = config.retrieval_topk  # fallback to default

    # Perform batch retrieval. Some retrievers return only results when scores
    # are not requested, so only unpack scores on the score path.
    search_output = retriever.batch_search(
        query_list=request.queries,
        num=request.topk,
        return_score=request.return_scores
    )
    if request.return_scores:
        results, scores = search_output
    else:
        results = search_output[0] if isinstance(search_output, tuple) else search_output
        scores = None
    
    # Format response
    resp = []
    for i, single_result in enumerate(results):
        if request.return_scores:
            # If scores are returned, combine them with results
            combined = []
            for doc, score in zip(single_result, scores[i]):
                combined.append({"document": doc, "score": score})
            resp.append(combined)
        else:
            resp.append(single_result)
    return {"result": resp}


if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(description="Launch the local faiss retriever.")
    parser.add_argument("--index_path", type=str, default="/home/peterjin/mnt/index/wiki-18/e5_Flat.index", help="Corpus indexing file.")
    parser.add_argument("--corpus_path", type=str, default="/home/peterjin/mnt/data/retrieval-corpus/wiki-18.jsonl", help="Local corpus file.")
    parser.add_argument("--topk", type=int, default=3, help="Number of retrieved passages for one query.")
    parser.add_argument("--retriever_name", type=str, default="e5", help="Name of the retriever model.")
    parser.add_argument("--retriever_model", type=str, default="intfloat/e5-base-v2", help="Path of the retriever model.")
    parser.add_argument('--faiss_gpu', action='store_true', help='Use GPU for computation')
    parser.add_argument("--port", type=int, default=8000, help="Port to bind.")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host address to bind.")
    parser.add_argument("--retrieval-batch-size", type=int, default=64,
                        help="Maximum queries per encoder/FAISS batch; all queries are still processed.")
    parser.add_argument(
        "--access-log",
        action="store_true",
        help="Enable uvicorn per-request access logs.",
    )

    args = parser.parse_args()
    if args.retrieval_batch_size <= 0:
        parser.error("--retrieval-batch-size must be a positive integer")

    # 1) Build a config (could also parse from arguments).
    #    In real usage, you'd parse your CLI arguments or environment variables.
    config = Config(
        retrieval_method = args.retriever_name,  # or "dense"
        index_path=args.index_path,
        corpus_path=args.corpus_path,
        retrieval_topk=args.topk,
        faiss_gpu=args.faiss_gpu,
        retrieval_model_path=args.retriever_model,
        retrieval_pooling_method="mean",
        retrieval_query_max_length=256,
        retrieval_use_fp16=True,
        retrieval_batch_size=args.retrieval_batch_size,
    )

    # 2) Instantiate a global retriever so it is loaded once and reused.
    _startup_logger.info("Initializing retriever")
    retriever = get_retriever(config)
    print(f"[RETRIEVER] pid={os.getpid()} batch_size={config.retrieval_batch_size}", flush=True)
    
    # 3) Launch the server. By default, it listens on http://127.0.0.1:8000
    _startup_logger.info("Initialization complete; starting HTTP server on %s:%s", args.host, args.port)
    if _startup_diagnostics:
        faulthandler.cancel_dump_traceback_later()
    uvicorn.run(app, host=args.host, port=args.port, access_log=args.access_log)
