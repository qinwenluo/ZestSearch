#!/usr/bin/env python3
"""Optional configurable launcher for the unmodified upstream retriever."""

import argparse
from pathlib import Path
import socket


def serve(upstream, host, port, port_file=None):
    if port_file is None:
        upstream.uvicorn.run(upstream.app, host=host, port=port)
        return
    # Hold the chosen socket until Uvicorn takes over; port=0 is race-free.
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        sock.bind((host, port))
        actual_port = sock.getsockname()[1]
        path = Path(port_file)
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(str(actual_port) + "\n", encoding="utf-8")
        temporary.replace(path)
        config = upstream.uvicorn.Config(upstream.app, host=host, port=actual_port)
        print(f"Retriever bound to {host}:{actual_port}", flush=True)
        upstream.uvicorn.Server(config).run(sockets=[sock])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-path", required=True)
    parser.add_argument("--corpus-path", required=True)
    parser.add_argument("--retriever-model", required=True)
    parser.add_argument("--retriever-name", default="e5")
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--faiss-gpu", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=28711)
    parser.add_argument("--port-file", help="Write the bound port here; --port 0 chooses a free port")
    args = parser.parse_args()
    if __package__:
        from .vendor import retrieval_server as upstream
    else:
        from vendor import retrieval_server as upstream
    upstream.config = upstream.Config(
        retrieval_method=args.retriever_name, index_path=args.index_path,
        corpus_path=args.corpus_path, retrieval_topk=args.topk,
        faiss_gpu=args.faiss_gpu, retrieval_model_path=args.retriever_model,
        retrieval_pooling_method="mean", retrieval_query_max_length=256,
        retrieval_use_fp16=True, retrieval_batch_size=512,
    )
    upstream.retriever = upstream.get_retriever(upstream.config)
    serve(upstream, args.host, args.port, args.port_file)


if __name__ == "__main__":
    main()
