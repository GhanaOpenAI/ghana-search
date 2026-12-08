#!/usr/bin/env python3
"""Build/download/update the offline Ghana Search chunk index.

Examples:
  python scripts/build_chunk_index.py download-corpus
  python scripts/build_chunk_index.py build --corpus ghana_mcp/data/ghana_search_corpus.jsonl
  python scripts/build_chunk_index.py build --no-corpus   # only local dbs/seed/agencies
  python scripts/build_chunk_index.py download-index
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, ROOT)

from ghana_mcp.chunk_index import (
    DEFAULT_CORPUS_PATH,
    DEFAULT_INDEX_NPZ,
    DEFAULT_META_DB,
    DEFAULT_MODEL,
    build_chunk_index,
    download_corpus_from_hf,
)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    dc = sub.add_parser("download-corpus")
    dc.add_argument("--repo", default="ghanaopenai/ghana-search-corpus")
    dc.add_argument("--filename", default="ghana_search_corpus.jsonl")
    dc.add_argument("--out", default=DEFAULT_CORPUS_PATH)

    di = sub.add_parser("download-index")
    di.add_argument("--repo", default=os.environ.get("GHANA_SEARCH_INDEX_REPO", "ghanaopenai/ghana-search-index"))
    di.add_argument("--out-dir", default=os.path.dirname(DEFAULT_INDEX_NPZ))

    b = sub.add_parser("build")
    b.add_argument("--corpus", default=DEFAULT_CORPUS_PATH)
    b.add_argument("--no-corpus", action="store_true")
    b.add_argument("--out-npz", default=DEFAULT_INDEX_NPZ)
    b.add_argument("--out-meta-db", default=DEFAULT_META_DB)
    b.add_argument("--model", default=DEFAULT_MODEL)
    b.add_argument("--batch-size", type=int, default=8192)
    b.add_argument("--max-chunks-per-doc", type=int, default=8)

    up = sub.add_parser("push-index")
    up.add_argument("--repo", default=os.environ.get("GHANA_SEARCH_INDEX_REPO", "ghanaopenai/ghana-search-index"))
    up.add_argument("--npz", default=DEFAULT_INDEX_NPZ)
    up.add_argument("--meta-db", default=DEFAULT_META_DB)

    args = p.parse_args()
    if args.cmd == "download-corpus":
        path = download_corpus_from_hf(dest_path=args.out, repo_id=args.repo, filename=args.filename)
        print(json.dumps({"downloaded": path, "bytes": os.path.getsize(path)}, indent=2))
        return
    if args.cmd == "download-index":
        from huggingface_hub import hf_hub_download
        os.makedirs(args.out_dir, exist_ok=True)
        out = {}
        for name in ["chunk_index.npy", "chunk_index_ids.npz", "chunk_index_meta.db"]:
            pth = hf_hub_download(repo_id=args.repo, filename=name, repo_type="dataset", local_dir=args.out_dir, local_dir_use_symlinks=False)
            out[name] = {"path": pth, "bytes": os.path.getsize(pth)}
        print(json.dumps(out, indent=2))
        return
    if args.cmd == "push-index":
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(repo_id=args.repo, repo_type="dataset", exist_ok=True)
        files = [args.meta_db, args.npz.replace(".npz", "_ids.npz"), args.npz.replace(".npz", ".npy")]
        out = {}
        for f in files:
            if not os.path.exists(f):
                raise SystemExit(f"Missing index file: {f}")
            api.upload_file(path_or_fileobj=f, path_in_repo=os.path.basename(f), repo_id=args.repo, repo_type="dataset")
            out[os.path.basename(f)] = {"bytes": os.path.getsize(f)}
        print(json.dumps({"repo": args.repo, "uploaded": out}, indent=2))
        return
    if args.cmd == "build":
        stats = build_chunk_index(
            corpus_path=args.corpus,
            out_npz=args.out_npz,
            out_meta_db=args.out_meta_db,
            model_name=args.model,
            batch_size=args.batch_size,
            max_chunks_per_doc=args.max_chunks_per_doc,
            include_corpus_jsonl=not args.no_corpus,
        )
        print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
