import pytest

from livo_intelligence.nlp.preprocessing import (
    ReviewInput,
    preprocess_reviews,
    split_review_into_snippets,
)


def test_split_review_on_sentences_and_english_hinglish_connectors() -> None:
    review = ReviewInput(
        review_id="rev-1",
        hotel_id="hotel-7",
        rating=3,
        content=(
            "The room was super clean, but the wifi was very slow. "
            "Khana bahut accha tha lekin staff thoda rude tha; "
            "location mast hai par parking cramped thi. "
            "Price high tha magar service fast thi, halanki AC noisy tha."
        ),
    )

    snippets = split_review_into_snippets(review)
    texts = [s.text for s in snippets]

    assert texts == [
        "The room was super clean",
        "the wifi was very slow",
        "Khana bahut accha tha",
        "staff thoda rude tha",
        "location mast hai",
        "parking cramped thi",
        "Price high tha",
        "service fast thi",
        "AC noisy tha",
    ]
    assert [s.snippet_id for s in snippets] == [f"rev-1#s{i}" for i in range(len(texts))]
    assert all(s.review_id == "rev-1" and s.hotel_id == "hotel-7" for s in snippets)


@pytest.mark.parametrize(
    ("connector", "expected"),
    [
        ("however", ["Beds were comfortable", "the street outside was noisy"]),
        ("although", ["Pool area looked nice", "water felt freezing cold"]),
        ("yet", ["Check-in took long", "the receptionist apologized politely"]),
    ],
)
def test_split_handles_additional_contrastive_connectors(
    connector: str,
    expected: list[str],
) -> None:
    review = ReviewInput(
        review_id="rev-2",
        hotel_id="hotel-7",
        rating=4,
        content=f"{expected[0]} {connector} {expected[1]}.",
    )

    snippets = split_review_into_snippets(review)
    assert [s.text for s in snippets] == expected


def test_split_handles_par_contrastive_vs_locative() -> None:
    locative = ReviewInput(
        review_id="rev-loc",
        hotel_id="hotel-7",
        rating=2,
        content="Reception par koi staff nahi tha.",
    )
    contrastive = ReviewInput(
        review_id="rev-con",
        hotel_id="hotel-7",
        rating=3,
        content="Room clean hai par slow.",
    )

    assert [s.text for s in split_review_into_snippets(locative)] == [
        "Reception par koi staff nahi tha"
    ]
    assert [s.text for s in split_review_into_snippets(contrastive)] == [
        "Room clean hai",
        "slow",
    ]


def test_preprocess_reviews_skips_blank_or_punctuation_only_reviews() -> None:
    reviews = [
        ReviewInput(review_id="r1", hotel_id="h1", rating=5, content="   ...  "),
        ReviewInput(review_id="r2", hotel_id="h1", rating=4, content="Great breakfast!"),
    ]

    snippets = preprocess_reviews(reviews)
    assert len(snippets) == 1
    assert snippets[0].review_id == "r2"
    assert snippets[0].text == "Great breakfast"
