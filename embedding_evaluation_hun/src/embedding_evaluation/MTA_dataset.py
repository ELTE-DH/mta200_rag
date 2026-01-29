#!/usr/bin/env python3
import sys
from functools import partial
import semchunk
import argparse
import csv
import json
import logging
from pathlib import Path
from itertools import count
from typing import Dict, List, Literal, Tuple, Union

from embedding_evaluation.utils import BaseChunker, KamradtModifiedChunker, SemchunkChunker, SentenceBERT

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)


class BEIRCorpusDoc(Dict):
    pass


BEIRCorpus = Dict[str, BEIRCorpusDoc]
BEIRQueries = Dict[str, str]
BEIRQRels = Dict[str, Dict[str, Union[int, float]]]


def load_metadata(csv_path: Path) -> Dict[str, str]:
    """
    Load document metadata from a CSV file with columns "filename" and "title".
    Filenames should be in the format "something.txt".
    """
    logging.info(f"Loading metadata from {csv_path}")
    metadata = {}
    with csv_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            metadata[row["filename"]] = row["title"]
    logging.info(f"Loaded {len(metadata)} metadata entries")
    return metadata


def load_qa_files(qa_dir: Path) -> List[Dict]:
    """
    Load all QA files in the given directory.
    Each QA file is expected to have a filename ending with "_qa.json".
    A new key "source_filename" is added to each loaded document,
    obtained by replacing the "_qa.json" suffix with ".txt".
    """
    logging.info(f"Loading QA files from directory: {qa_dir}")
    documents = []
    for qa_file in qa_dir.glob("*_qa.json"):
        logging.info(f"Processing file: {qa_file.name}")
        with qa_file.open("r") as f:
            data = json.load(f)
        base_filename = qa_file.name.replace("_qa.json", ".txt")
        data["source_filename"] = base_filename
        documents.append(data)
    logging.info(f"Loaded {len(documents)} QA files")
    return documents

def process_documents(
    documents: List[Dict],
    metadata: Dict[str, str],
    chunker: BaseChunker,
) -> Tuple[BEIRCorpus, BEIRQueries, BEIRQRels]:
    logging.info("Processing documents to create BEIR corpus, queries, and qrels...")
    corpus: BEIRCorpus = {}
    queries: BEIRQueries = {}
    qrels: BEIRQRels = {}

    doc_id_counter = count(1)
    query_id_counter = count(1)
    total_chunks = 0
    total_qas_assigned = 0

    for document in documents:
        source_filename = document.get("source_filename", "")
        title = metadata.get(source_filename, f"Document {source_filename}")
        context = document["context"]
        logging.info(
            f"Processing document: {source_filename} with title: '{title}' (context length: {len(context)} characters)"
        )

        chunks, boundaries = chunker.split_text(context)
        logging.info(f"Document {source_filename}: produced {len(chunks)} chunks")
        total_chunks += len(chunks)

        chunk_ids = []
        for i, chunk in enumerate(chunks, 1):
            doc_id = f"doc{next(doc_id_counter)}"
            full_title = f"{title}"
            corpus[doc_id] = {"title": full_title, "text": chunk}
            chunk_ids.append(doc_id)

        if "qas" in document:
            for qa in document["qas"]:
                answer = qa.get("answer", {})
                ans_start = answer.get("start")
                ans_end = answer.get("end")
                if ans_start is None or ans_end is None:
                    continue

                matched_chunks = []
                for i, (start, end) in enumerate(boundaries):
                    if ans_start < end and start < ans_end:
                        matched_chunks.append(chunk_ids[i])

                if matched_chunks:
                    qid = f"q{next(query_id_counter)}"
                    logging.info(f"Question {qid} has {len(matched_chunks)} overlapped chunks with its answer.")
                    queries[qid] = qa["question"]
                    qrels[qid] = {}
                    for doc_id in matched_chunks:
                        qrels[qid][doc_id] = 1
                    total_qas_assigned += 1
                else:
                    raise Exception(f"No chunks found for {source_filename}'s question: {qa['fixed_question']}, please resolve. Boundaries: {boundaries}, ans_start: {ans_start}, ans_end: {ans_end}")

    logging.info(f"Total corpus documents (chunks): {len(corpus)}")
    logging.info(
        f"Total queries assigned: {len(queries)} (from {total_qas_assigned} QA assignments)"
    )
    return corpus, queries, qrels


def write_beir_files(
    corpus: BEIRCorpus,
    queries: BEIRQueries,
    qrels: BEIRQRels,
    corpus_path: Path,
    queries_path: Path,
    qrels_path: Path,
) -> None:
    """
    Write the BEIR dataset files:
      - corpus: JSONL file with one JSON object per document (fields _id, title, text)
      - queries: JSONL file with one JSON object per query (fields _id, text)
      - qrels: TSV file with columns: query, doc, reward
    """
    logging.info(f"Writing BEIR corpus to {corpus_path}")
    with corpus_path.open("w") as cpf:
        for doc_id, doc in corpus.items():
            cpf.write(
                json.dumps({"_id": doc_id, "title": doc["title"], "text": doc["text"]})
                + "\n"
            )

    logging.info(f"Writing BEIR queries to {queries_path}")
    with queries_path.open("w") as qpf:
        for qid, query in queries.items():
            qpf.write(json.dumps({"_id": qid, "text": query}) + "\n")

    logging.info(f"Writing BEIR qrels to {qrels_path}")
    with qrels_path.open("w", newline="") as qrpf:
        writer = csv.writer(qrpf, delimiter="\t", lineterminator="\n")
        writer.writerow(["query", "doc", "reward"])
        for qid, doc_dict in qrels.items():
            for doc_id, reward in doc_dict.items():
                writer.writerow([qid, doc_id, reward])
    logging.info("Finished writing BEIR dataset files.")


def main():
    parser = argparse.ArgumentParser(
        description="Combine multiple QA files and transform them into a BEIR dataset."
    )
    parser.add_argument(
        "--chunker", choices=["kamradt", "recursive"], default="recursive"
    )
    parser.add_argument(
        "--qa_dir",
        type=str,
        required=True,
        help="Directory containing QA files (e.g., files ending with _qa.json)",
    )
    parser.add_argument(
        "--metadata_csv",
        type=str,
        required=True,
        help="CSV file with columns 'filename' and 'title'",
    )
    parser.add_argument(
        "--corpus_out",
        type=str,
        required=True,
        help="Output path for BEIR corpus (jsonl)",
    )
    parser.add_argument(
        "--queries_out",
        type=str,
        required=True,
        help="Output path for BEIR queries (jsonl)",
    )
    parser.add_argument(
        "--qrels_out",
        type=str,
        required=True,
        help="Output path for BEIR qrels (tsv)",
    )
    parser.add_argument(
        "--min_chunk_size",
        type=int,
        help="Minimum chunk size (required if chunker is kamradt)",
    )
    parser.add_argument(
        "--avg_chunk_size",
        type=int,
        help="Average chunk size (required if chunker is kamradt)",
    )
    parser.add_argument(
        "--max_chunk_size",
        type=int,
        help="Maximum chunk size (required if chunker is kamradt or recursive)",
    )
    parser.add_argument(
        "--overlap",
        type=float,
        default=0.1,
        help="Overlap ratio for recursive chunking (default: 0.1, required if chunker is recursive)",
    )
    args = parser.parse_args()

    # Argument validation based on chunker type
    if args.chunker == "kamradt":
        if args.min_chunk_size is None or args.avg_chunk_size is None or args.max_chunk_size is None:
            parser.error("--min_chunk_size, --avg_chunk_size, and --max_chunk_size are required when chunker is kamradt")
    elif args.chunker == "recursive":
        if args.max_chunk_size is None:
            parser.error("--max_chunk_size is required when chunker is recursive")
        if args.overlap is None:
            parser.error("--overlap is required when chunker is recursive")


    logging.info("Starting BEIR dataset transformation...")

    qa_dir = Path(args.qa_dir)
    metadata_csv = Path(args.metadata_csv)
    corpus_out = Path(args.corpus_out)
    queries_out = Path(args.queries_out)
    qrels_out = Path(args.qrels_out)

    # Load metadata mapping from the CSV file.
    metadata = load_metadata(metadata_csv)
    # Load all QA files from the specified directory.
    documents = load_qa_files(qa_dir)
    # Initialize the chunker.
    logging.info("Initializing chunker...")
    chunker_type: Literal["kamradt", "recursive"] = args.chunker
    if chunker_type == "kamradt":
        chunker = KamradtModifiedChunker(
            embedding_model=SentenceBERT("intfloat/multilingual-e5-large"),
            avg_chunk_size=args.avg_chunk_size,
            min_chunk_size=args.min_chunk_size,
            max_chunk_size=args.max_chunk_size
        )
    elif chunker_type == "recursive":
        chunker = SemchunkChunker(args.max_chunk_size, args.overlap)
    logging.info("Processing documents...")
    # Process documents to create BEIR corpus, queries, and qrels.
    corpus, queries, qrels = process_documents(documents, metadata, chunker)
    # Write out the BEIR dataset files.
    write_beir_files(corpus, queries, qrels, corpus_out, queries_out, qrels_out)

    logging.info("BEIR dataset transformation completed successfully.")


if __name__ == "__main__":
    main()
