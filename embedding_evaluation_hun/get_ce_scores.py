import argparse
import csv
import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Tuple, Set

try:
    from sentence_transformers import CrossEncoder
    import torch # Required for dtype and device management
except ImportError:
    print("Error: Required libraries (sentence-transformers, torch) not found.")
    print("Please install them: pip install sentence-transformers torch")
    exit(1)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def load_corpus(corpus_file: Path) -> Dict[str, Dict[str, str]]:
    """Loads the corpus from a .jsonl file."""
    logger.info(f"Loading corpus from: {corpus_file}")
    if not corpus_file.is_file():
        logger.error(f"Corpus file not found: {corpus_file}")
        raise FileNotFoundError(f"Corpus file not found: {corpus_file}")

    corpus = {}
    with open(corpus_file, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                doc = json.loads(line.strip())
                doc_id = doc.get("_id")
                if doc_id:
                    doc['text'] = doc.get('text', '')
                    doc['title'] = doc.get('title', '')
                    corpus[doc_id] = doc
                else:
                    logger.warning("Found document line without '_id', skipping.")
            except json.JSONDecodeError:
                logger.warning(f"Skipping invalid JSON line in corpus file: {line.strip()}")
    logger.info(f"Loaded {len(corpus)} documents.")
    return corpus

def load_queries(queries_file: Path) -> Dict[str, str]:
    """Loads queries from a .jsonl file."""
    logger.info(f"Loading queries from: {queries_file}")
    if not queries_file.is_file():
        logger.error(f"Queries file not found: {queries_file}")
        raise FileNotFoundError(f"Queries file not found: {queries_file}")

    queries = {}
    with open(queries_file, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                query = json.loads(line.strip())
                query_id = query.get("_id")
                query_text = query.get("text")
                if query_id and query_text is not None:
                    queries[query_id] = query_text
                else:
                    logger.warning("Found query line without '_id' or 'text', skipping.")
            except json.JSONDecodeError:
                logger.warning(f"Skipping invalid JSON line in queries file: {line.strip()}")
    logger.info(f"Loaded {len(queries)} queries.")
    return queries

def load_qrels(qrels_file: Path) -> Dict[str, Dict[str, int]]:
    """Loads query relevance information from a .tsv file (BEIR format)."""
    logger.info(f"Loading QRELs from: {qrels_file}")
    if not qrels_file.is_file():
        logger.error(f"QRELs file not found: {qrels_file}")
        raise FileNotFoundError(f"QRELs file not found: {qrels_file}")

    qrels = {}
    with open(qrels_file, 'r', encoding='utf-8') as f:
        reader = csv.reader(f, delimiter="\t")
        try:
            header = next(reader) # Skip header
            if header != ["query-id", "corpus-id", "score"]:
                 logger.warning(f"QRELs file header mismatch. Expected ['query-id', 'corpus-id', 'score'], got {header}. Proceeding cautiously.")
        except StopIteration:
             logger.error(f"QRELs file {qrels_file} appears to be empty or missing header.")
             return {} # Return empty dict if file is empty

        for i, row in enumerate(reader):
            if len(row) == 3:
                query_id, corpus_id, score_str = row
                try:
                    score = int(score_str)
                    if query_id not in qrels:
                        qrels[query_id] = {}
                    qrels[query_id][corpus_id] = score
                except ValueError:
                    logger.warning(f"Skipping QRELs row {i+2} due to invalid score: {row}")
            else:
                 logger.warning(f"Skipping QRELs row {i+2} due to unexpected number of columns: {row}")

    logger.info(f"Loaded relevance information for {len(qrels)} queries from QRELs.")
    return qrels


def write_filtered_dataset(
    filtered_output_dir: Path,
    original_queries: Dict[str, str],
    original_corpus: Dict[str, Dict[str, str]],
    filtered_pairs_data: List[Dict], # Contains {'query_id': qid, 'corpus_id': cid, 'original_qrel_score': score}
):
    """Writes the filtered queries, corpus, and qrels files."""
    filtered_output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Writing filtered dataset to: {filtered_output_dir}")

    kept_query_ids = {p['query_id'] for p in filtered_pairs_data}
    kept_corpus_ids = {p['corpus_id'] for p in filtered_pairs_data}

    queries_out_path = filtered_output_dir / "questions.jsonl"
    with open(queries_out_path, 'w', encoding='utf-8') as f:
        count = 0
        for query_id, query_text in original_queries.items():
            if query_id in kept_query_ids:
                json.dump({"_id": query_id, "text": query_text}, f)
                f.write("\n")
                count += 1
    logger.info(f"Wrote {count} queries to {queries_out_path}")

    corpus_out_path = filtered_output_dir / "corpus.jsonl"
    with open(corpus_out_path, 'w', encoding='utf-8') as f:
        count = 0
        for corpus_id, doc_data in original_corpus.items():
            if corpus_id in kept_corpus_ids:
                output_doc = {
                    "_id": corpus_id,
                    "title": doc_data.get("title", ""),
                    "text": doc_data.get("text", "")
                }
                json.dump(output_doc, f)
                f.write("\n")
                count += 1
    logger.info(f"Wrote {count} documents to {corpus_out_path}")

    qrels_out_path = filtered_output_dir / "qrel.tsv"
    with open(qrels_out_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f, delimiter='\t')
        writer.writerow(["query-id", "corpus-id", "score"]) 
        count = 0
        for pair_data in filtered_pairs_data:
            writer.writerow([
                pair_data['query_id'],
                pair_data['corpus_id'],
                pair_data['original_qrel_score']
            ])
            count += 1
    logger.info(f"Wrote {count} relevance pairs to {qrels_out_path}")



def main(args):
    start_time = time.time()

    input_dir = Path(args.input_dir)
    corpus_file = input_dir / "corpus.jsonl"
    queries_file = input_dir / "questions.jsonl"
    qrels_file = input_dir / "qrel.tsv"
    output_csv_file = Path(args.output_csv)
    filtered_output_dir = Path(args.filtered_output_dir) # New output dir

    # Load data
    try:
        original_corpus = load_corpus(corpus_file)
        original_queries = load_queries(queries_file)
        original_qrels = load_qrels(qrels_file)
    except FileNotFoundError:
        return # Error already logged

    if not original_corpus or not original_queries or not original_qrels:
        logger.error("Original corpus, queries, or QRELs are empty or failed to load. Cannot proceed.")
        return

    logger.info(f"Initializing sentence_transformers CrossEncoder model: {args.model_name}")
    use_cuda = args.use_gpu and torch.cuda.is_available()
    device = 'cuda' if use_cuda else 'cpu'
    if args.use_gpu and not use_cuda:
        logger.warning("GPU requested but CUDA not available. Using CPU.")

    model_args = {'torch_dtype': torch.float16} if use_cuda else {}
    if use_cuda: logger.info("Attempting to load model in FP16 on GPU.")

    try:
        cross_encoder = CrossEncoder(
            args.model_name, max_length=args.max_length, device=device,
            tokenizer_args={'model_max_length': args.max_length}, **model_args
        )
        if use_cuda and 'torch_dtype' in model_args:
            cross_encoder.model.half().eval()
    except Exception as e:
        logger.error(f"Failed to initialize CrossEncoder model '{args.model_name}': {e}")
        return

    logger.info(f"Using device: {cross_encoder.device}")
    if use_cuda and 'torch_dtype' in model_args:
        logger.info(f"Model loaded with dtype: {next(cross_encoder.model.parameters()).dtype}")

    logger.info("Preparing sentence pairs based on *original* QRELs information...")
    pairs_to_score_meta: List[Tuple[str, str]] = [] 
    sentence_pairs_for_model: List[Tuple[str, str]] = [] 
    missing_q_count = 0
    missing_d_count = 0
    total_qrels_pairs = 0

    for query_id, doc_scores in original_qrels.items():
        if query_id not in original_queries:
            if missing_q_count < 10: logger.warning(f"Query ID '{query_id}' from QRELs not found in queries. Skipping.")
            missing_q_count += 1
            continue

        query_text = original_queries[query_id]
        for corpus_id in doc_scores.keys():
            total_qrels_pairs += 1
            if corpus_id not in original_corpus:
                if missing_d_count < 10: logger.warning(f"Corpus ID '{corpus_id}' for QREL '{query_id}' not found in corpus. Skipping.")
                missing_d_count += 1
                continue

            doc_info = original_corpus[corpus_id]
            doc_text = (doc_info.get("title", "") + " " + doc_info.get("text", "")).strip()

            pairs_to_score_meta.append((query_id, corpus_id))
            sentence_pairs_for_model.append((query_text, doc_text))

    if missing_q_count > 0: logger.warning(f"Total queries from QRELs missing: {missing_q_count}")
    if missing_d_count > 0: logger.warning(f"Total documents from QRELs missing: {missing_d_count}")
    logger.info(f"Prepared {len(sentence_pairs_for_model)} pairs for scoring (out of {total_qrels_pairs} pairs listed in QRELs).")

    if not sentence_pairs_for_model:
        logger.error("No valid pairs found to score based on original QRELs.")
        return

    logger.info(f"Predicting scores for {len(sentence_pairs_for_model)} relevant pairs...")
    try:
        scores = cross_encoder.predict(
            sentence_pairs_for_model,
            batch_size=args.predict_batch_size,
            show_progress_bar=True
        )
    except Exception as e:
        logger.error(f"Error during prediction: {e}")
        if 'CUDA out of memory' in str(e): logger.error("CUDA out of memory. Try reducing --predict_batch_size.")
        return 

    output_csv_file.parent.mkdir(parents=True, exist_ok=True)
    logger.info(f"Writing raw cross-encoder scores for {len(scores)} pairs to: {output_csv_file}")
    with open(output_csv_file, 'w', newline='', encoding='utf-8') as f_out:
        writer = csv.writer(f_out)
        writer.writerow(["query-id", "corpus-id", "cross_encoder_score"]) 
        for i, score in enumerate(scores):
            query_id, corpus_id = pairs_to_score_meta[i]
            writer.writerow([query_id, corpus_id, float(score)])
    logger.info(f"Raw scores CSV saved to {output_csv_file}")

    logger.info(f"Filtering pairs with cross-encoder score >= {args.score_threshold}...")
    filtered_pairs_data = []
    for i, score in enumerate(scores):
        if score >= args.score_threshold:
            query_id, corpus_id = pairs_to_score_meta[i]
            original_qrel_score = original_qrels.get(query_id, {}).get(corpus_id, None)
            if original_qrel_score is None:
                 logger.error(f"Consistency error: Cannot find original QREL score for pair ({query_id}, {corpus_id}). Skipping for filtered output.")
                 continue

            filtered_pairs_data.append({
                'query_id': query_id,
                'corpus_id': corpus_id,
                'cross_encoder_score': float(score), 
                'original_qrel_score': original_qrel_score
            })

    logger.info(f"Found {len(filtered_pairs_data)} pairs passing the threshold.")

    if not filtered_pairs_data:
        logger.warning("No pairs passed the threshold. Filtered dataset files will be empty or contain only headers.")
        filtered_output_dir.mkdir(parents=True, exist_ok=True)
        (filtered_output_dir / "queries.jsonl").touch()
        (filtered_output_dir / "corpus.jsonl").touch()
        with open(filtered_output_dir / "qrels.tsv", 'w', newline='', encoding='utf-8') as f:
             writer = csv.writer(f, delimiter='\t')
             writer.writerow(["query-id", "corpus-id", "score"])
    else:
        write_filtered_dataset(
            filtered_output_dir=filtered_output_dir,
            original_queries=original_queries,
            original_corpus=original_corpus,
            filtered_pairs_data=filtered_pairs_data
        )

    end_time = time.time()
    logger.info(f"Script finished. Total time: {end_time - start_time:.2f} seconds.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score QREL pairs with CrossEncoder & filter dataset based on score.")

    parser.add_argument(
        "--input_dir", type=str, required=True,
        help="Directory containing original corpus.jsonl, queries.jsonl, and qrels.tsv"
    )
    parser.add_argument(
        "--output_csv", type=str, required=True,
        help="Path to save the CSV file with *all* cross-encoder scores for input QREL pairs."
    )
    parser.add_argument( 
        "--filtered_output_dir", type=str, required=True,
        help="Directory to save the *filtered* dataset (queries.jsonl, corpus.jsonl, qrels.tsv)."
    )
    parser.add_argument( 
        "--score_threshold", type=float, required=True,
        help="Minimum cross-encoder score for a pair to be included in the filtered dataset."
    )
    parser.add_argument(
        "--model_name", type=str, required=True,
        help="Name or path of the CrossEncoder model."
    )
    parser.add_argument(
        "--predict_batch_size", type=int, default=32,
        help="Batch size for CrossEncoder predictions."
    )
    parser.add_argument(
        "--max_length", type=int, default=512,
        help="Maximum sequence length for the CrossEncoder model."
    )
    parser.add_argument(
        "--use_gpu", action='store_true',
        help="Use GPU for predictions if CUDA is available (attempts FP16 loading)."
    )

    cli_args = parser.parse_args()
    main(cli_args)
