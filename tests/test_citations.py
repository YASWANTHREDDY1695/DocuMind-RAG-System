import pytest
from langchain_core.documents import Document

from core.citations import MISSING, SUPPORTED, WEAK, check_citations

DOCS = [
    Document(page_content="The encoder is composed of a stack of N = 6 identical layers.", metadata={"source": "attention.pdf", "page": 2}),
    Document(page_content="We trained on 4.5 million sentence pairs using 8 NVIDIA P100 GPUs.", metadata={"source": "attention.pdf", "page": 6}),
]


def statuses(answer):
    return [c["status"] for c in check_citations(answer, DOCS)]


@pytest.mark.parametrize("answer, expected", [
    ("The encoder is a stack of 6 identical layers [Source: attention.pdf, Page: 3].", SUPPORTED),
    ("The encoder stacks 6 identical layers [Source: Attention.pdf, Page: 3].", SUPPORTED),
    ("The encoder is a stack of 12 identical layers [Source: attention.pdf, Page: 3].", WEAK),
    ("The authors won an award in Paris [Source: attention.pdf, Page: 3].", WEAK),
    ("The encoder is a stack of 6 identical layers [Source: attention.pdf, Page: 9].", MISSING),
    ("The encoder is a stack of 6 identical layers [Source: context, Page: 1].", MISSING),
])
def test_status(answer, expected):
    assert statuses(answer) == [expected]


def test_each_citation_is_checked_against_its_own_sentence():
    answer = (
        "The encoder has 6 identical layers [Source: attention.pdf, Page: 3]. "
        "Training used 8 P100 GPUs [Source: attention.pdf, Page: 7]. "
        "Training used 99 P100 GPUs [Source: attention.pdf, Page: 7]."
    )
    assert statuses(answer) == [SUPPORTED, SUPPORTED, WEAK]


def test_several_pages_and_shared_claims():
    assert statuses("The encoder has 6 identical layers [Source: attention.pdf, Pages: 3, 9].") == [SUPPORTED, MISSING]
    assert statuses("The encoder has 6 identical layers [Source: attention.pdf, Page: 3] [Source: other.pdf, Page: 1].") == [SUPPORTED, MISSING]


def test_answers_without_citations():
    assert check_citations("I don't know.", DOCS) == []
