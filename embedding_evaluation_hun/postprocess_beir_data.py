#!/usr/bin/env python3
import argparse
import json
import csv
import logging
from pathlib import Path
from itertools import count
from typing import Dict

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

def postprocess_queries(queries_in: Path, queries_out: Path) -> Dict[str, str]:
    """
    Reads the input queries JSONL file (each line a JSON object with keys "_id" and "text"),
    and consolidates duplicate questions by text. Each unique question is assigned a new query ID.
    
    Writes the unique queries to queries_out (JSONL), one per line.
    
    Returns a mapping from the old query IDs to the new query IDs.
    """
    query_text_to_new_id = {}
    old_to_new: Dict[str, str] = {}
    unique_queries = []
    new_id_counter = count(1)
    
    with queries_in.open("r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            query_obj = json.loads(line)
            old_id = query_obj["_id"]
            text = query_obj["text"]
            if text in query_text_to_new_id:
                new_id = query_text_to_new_id[text]
            else:
                new_id = f"q{next(new_id_counter)}"
                query_text_to_new_id[text] = new_id
                unique_queries.append({"_id": new_id, "text": text})
            old_to_new[old_id] = new_id

    with queries_out.open("w") as outf:
        for query in unique_queries:
            outf.write(json.dumps(query) + "\n")
            
    logging.info(f"Postprocessed queries: {len(unique_queries)} unique queries produced.")
    return old_to_new

def postprocess_qrels(qrels_in: Path, qrels_out: Path, old_to_new: Dict[str, str]) -> None:
    """
    Reads the input qrels TSV file (with header: query, doc, reward) and updates
    each row's query ID using the old_to_new mapping. If a query appears more than once,
    multiple document relations will be merged under the new query id.
    
    Writes the updated qrels to qrels_out (TSV).
    """
    new_qrels: Dict[str, Dict[str, str]] = {}
    with qrels_in.open("r", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader)  # skip header
        for row in reader:
            if not row or len(row) < 3:
                continue
            old_qid, doc_id, reward = row[0], row[1], row[2]
            new_qid = old_to_new.get(old_qid)
            if new_qid is None:
                logging.warning(f"Old query id {old_qid} not found in mapping; skipping row.")
                continue
            if new_qid not in new_qrels:
                new_qrels[new_qid] = {}
            new_qrels[new_qid][doc_id] = reward

    with qrels_out.open("w", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["query", "doc", "reward"])
        for qid, doc_dict in new_qrels.items():
            for doc_id, reward in doc_dict.items():
                writer.writerow([qid, doc_id, reward])
    logging.info("Postprocessed qrels file written.")

def main():
    parser = argparse.ArgumentParser(
        description="Post-process queries and qrels to merge duplicate questions."
    )
    parser.add_argument(
        "--queries_in",
        type=str,
        required=True,
        help="Input JSONL file with queries.",
    )
    parser.add_argument(
        "--qrels_in",
        type=str,
        required=True,
        help="Input TSV file with qrels.",
    )
    parser.add_argument(
        "--queries_out",
        type=str,
        required=True,
        help="Output JSONL file for postprocessed queries.",
    )
    parser.add_argument(
        "--qrels_out",
        type=str,
        required=True,
        help="Output TSV file for postprocessed qrels.",
    )
    args = parser.parse_args()

    queries_in = Path(args.queries_in)
    qrels_in = Path(args.qrels_in)
    queries_out = Path(args.queries_out)
    qrels_out = Path(args.qrels_out)

    logging.info("Starting post-processing of queries and qrels...")
    old_to_new = postprocess_queries(queries_in, queries_out)
    postprocess_qrels(qrels_in, qrels_out, old_to_new)
    logging.info("Post-processing completed successfully.")

if __name__ == "__main__":
    main()
