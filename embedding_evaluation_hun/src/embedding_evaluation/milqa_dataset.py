import pathlib
from typing import List, Dict, Union
import csv
import itertools
import json
from itertools import count
from pathlib import Path
from typing import TypedDict, cast

from beir.datasets.data_loader import GenericDataLoader

class MilQAAnswer(TypedDict):
    end: str
    modanswer: List[str]
    start: str
    text: str
    type: List[str]


class MilQALongShortAnswers(TypedDict):
    long: List[MilQAAnswer]
    short: List[MilQAAnswer]


class MilQAQuestionAnswersBase(TypedDict):
    answers: List[MilQALongShortAnswers]
    is_impossible: bool
    question: str


class MilQAQuestionAnswers(MilQAQuestionAnswersBase, total=False):
    qtype: str


class MilQAParagraph(TypedDict):
    context: str
    qas: List[MilQAQuestionAnswers]


class MilQAParagraphs(TypedDict):
    paragraphs: List[MilQAParagraph]
    title: str


class MilQAFormat(TypedDict):
    version: str
    data: List[MilQAParagraphs]


class BEIRCorpusDoc(TypedDict):
    title: str
    text: str


BEIRCorpus = Dict[str, BEIRCorpusDoc]

BEIRQueries = Dict[str, str]

BEIRQRels = Dict[str, Dict[str, Union[int, float]]]


def get_milqa(
    path_to_dataset_train_file: Path, path_to_dataset_test_file: Path
) -> MilQAFormat:
    with (
        path_to_dataset_train_file.open() as train_file,
        path_to_dataset_test_file.open() as test_file,
    ):
        train_dataset_loaded: MilQAFormat = cast(MilQAFormat, json.load(train_file))
        test_dataset_loaded: MilQAFormat = cast(MilQAFormat, json.load(test_file))
        dataset: MilQAFormat = train_dataset_loaded
        dataset["data"] = dataset["data"] + test_dataset_loaded["data"]
        return dataset


def transform_milqa_for_beir(
    data: MilQAFormat,
    corpus_path: Union[Path, str],
    query_path: Union[Path, str],
    qrels_path: Union[Path, str],
) -> GenericDataLoader:
    if isinstance(corpus_path, str):
        corpus_path = Path(corpus_path)
    if isinstance(query_path, str):
        query_path = Path(query_path)
    if isinstance(qrels_path, str):
        qrels_path = Path(qrels_path)

    if corpus_path.exists() and query_path.exists() and qrels_path.exists():
        return GenericDataLoader(
            corpus_file=str(corpus_path),
            query_file=str(query_path),
            qrels_file=str(qrels_path),
        )

    corpus: BEIRCorpus = {}
    queries: BEIRQueries = {}
    qrels: BEIRQRels = {}
    paragraphs = itertools.chain(*[d["paragraphs"] for d in data["data"]])
    titles = [d["title"] for d in data["data"] for _ in d["paragraphs"]]
    question_ids_generator = count(1)
    for doc_id, title, paragraph in zip((f"doc{c}" for c in count(1)), titles, paragraphs):
        corpus[doc_id] = {"title": title, "text": paragraph["context"]}
        for query_id, qa in zip((f"q{c}" for c in question_ids_generator), paragraph["qas"]):
            if (
                qa["is_impossible"] or qa.get("qtype", None) == "Más a pontos válasz"
            ):  # Reproducing paper dataset
                continue  # , no non-extractive answers when benchmarking retrieval
            queries[query_id] = qa["question"]
            qrels[query_id] = {doc_id: 1}

    with (
        corpus_path.open("w") as cpf,
        query_path.open("w") as qpf,
        qrels_path.open("w", newline="") as qrpf,
    ):
        for id, doc in corpus.items():
            cpf.write(
                json.dumps({"_id": id, "title": doc["title"], "text": doc["text"]})
                + "\n"
            )
        for id, query in queries.items():
            qpf.write(json.dumps({"_id": id, "text": query}) + "\n")
        tsv_writer = csv.writer(qrpf, delimiter="\t", lineterminator="\n")
        tsv_writer.writerow(["query", "doc", "reward"])
        for query_id, doc_rew in qrels.items():
            for doc_id, reward in doc_rew.items():
                tsv_writer.writerow([query_id, doc_id, reward])
    return GenericDataLoader(
        corpus_file=str(corpus_path),
        query_file=str(query_path),
        qrels_file=str(qrels_path),
    )


data: MilQAFormat = get_milqa(
    pathlib.Path("train.MILQA-2023-03-27.squad.s.json"),
    pathlib.Path("test.MILQA-2023-03-27.squad.s.json"),
)
corpus, queries, qrels = transform_milqa_for_beir(
    data,
    "corpus.jsonl",
    "questions.jsonl",
    "qrel.tsv",
).load_custom()
