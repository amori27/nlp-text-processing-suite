import pytest

from src.preprocessor import TextPreprocessor, batch_preprocess
from src.sentiment import SentimentAnalyzer, get_sentiment_summary


@pytest.fixture(scope="module")
def pre():
    return TextPreprocessor()


def test_clean_text_strips_html_urls_and_symbols(pre):
    text = "<p>Hello   WORLD! Visit https://example.com & enjoy</p>"
    assert pre.clean_text(text) == "hello world! visit enjoy"


def test_clean_text_keeps_case_when_requested():
    assert TextPreprocessor(lowercase=False).clean_text("Hello World") == "Hello World"


def test_tokenize_and_stopwords(pre):
    tokens = pre.tokenize("The cats are running, quickly!")
    assert tokens == ["the", "cats", "are", "running", "quickly"]
    assert pre.remove_stopwords(tokens) == ["cats", "running", "quickly"]


@pytest.mark.parametrize("algorithm", ["porter", "lancaster", "snowball"])
def test_stemming(pre, algorithm):
    stems = pre.stem(["running", "cats"], algorithm=algorithm)
    assert stems[1] == "cat"
    assert stems[0].startswith("run")


def test_lemmatize(pre):
    assert pre.lemmatize(["cats", "geese"]) == ["cat", "goose"]


def test_regex_helpers(pre):
    text = "Loving #python with @alice and @bob in 2024!"
    assert pre.extract_hashtags(text) == ["python"]
    assert pre.extract_mentions(text) == ["alice", "bob"]
    assert pre.remove_numbers("abc123def") == "abcdef"
    assert pre.remove_punctuation("a,b.c!") == "abc"


def test_preprocess_pipeline():
    assert batch_preprocess(["The cats were sleeping on the mats."]) == [
        ["cat", "sleeping", "mat"]
    ]


@pytest.mark.parametrize("method", ["textblob", "vader"])
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("I love this product, it is excellent and wonderful!", "positive"),
        ("This is terrible, I hate it and it is awful.", "negative"),
        ("The package arrived on Tuesday.", "neutral"),
    ],
)
def test_sentiment_methods(method, text, expected):
    result = SentimentAnalyzer(method).analyze(text)
    assert result["sentiment"] == expected
    assert result["method"] == method


def test_unknown_sentiment_method():
    assert SentimentAnalyzer("other").analyze("x") == {"error": "Unknown method"}


def test_sentiment_summary():
    results = SentimentAnalyzer("vader").batch_analyze(
        ["Great!", "Awful.", "The box is brown."]
    )
    summary = get_sentiment_summary(results)
    assert summary["total"] == 3
    assert summary["positive"] == 1
    assert summary["negative"] == 1


def test_ner_extraction():
    pytest.importorskip("en_core_web_sm")
    from src.ner import (
        NERExtractor,
        extract_locations,
        extract_organizations,
        extract_people,
    )

    ner = NERExtractor()
    text = "Barack Obama visited Microsoft in Paris."
    assert extract_people(text, ner) == ["Barack Obama"]
    assert extract_organizations(text, ner) == ["Microsoft"]
    assert extract_locations(text, ner) == ["Paris"]

    summary = ner.visualize_entities(text)
    assert summary["total_entities"] == 3
    assert summary["entity_types"]["ORG"]["count"] == 1
    assert ner.get_unique_entities([text, "Paris is nice."]) >= {"Paris", "Microsoft"}
