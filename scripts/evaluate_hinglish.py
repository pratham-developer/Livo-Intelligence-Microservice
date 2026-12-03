"""Standalone manual evaluation script for English + Hinglish clustering and Groq synthesis.

Usage:
    .venv/bin/python scripts/evaluate_hinglish.py
Requires GROQ_API_KEY in environment or .env.
"""

import asyncio
import json

from livo_intelligence.config import ServiceSettings
from livo_intelligence.nlp.clustering import ClusteringConfig
from livo_intelligence.nlp.embeddings import create_embedding_encoder
from livo_intelligence.nlp.llm import create_llm_provider
from livo_intelligence.nlp.preprocessing import ReviewInput
from livo_intelligence.pipeline.analyzer import analyze_hotel_corpus

SAMPLE_REVIEWS: list[tuple[str, int, str]] = [
    ("r-1", 5, "The room was spotless and bathroom was super clean, lekin wifi slow tha."),
    ("r-2", 4, "Room bahut saaf tha par breakfast average tha."),
    ("r-3", 2, "Wi-Fi keeps disconnecting in the evening, however staff was very polite."),
    ("r-4", 5, "Bedsheets and towels were fresh and clean. Staff behaviour was warm and helpful."),
    ("r-5", 3, "Khana bahut tasty tha magar room thoda dusty laga."),
    ("r-6", 4, "Reception staff was super welcoming, yet wifi speed was terrible."),
    ("r-7", 5, "Bathroom aur room ekdum clean and hygienic tha."),
    (
        "r-8",
        2,
        "Breakfast buffet was cold and disappointing, but housekeeping kept the room clean.",
    ),
    ("r-9", 4, "Internet connection dropped every 10 minutes on the 3rd floor."),
    ("r-10", 5, "Staff bahut cooperative aur polite tha, check-in smooth raha."),
    ("r-11", 3, "Lunch aur dinner ka taste mast tha lekin room service slow thi."),
    ("r-12", 4, "Clean rooms and tidy washroom, although wifi signal in corner room was weak."),
    ("r-13", 5, "Housekeeping did a great job keeping everything clean."),
    ("r-14", 2, "Food quality at breakfast was poor and coffee tasted stale."),
    ("r-15", 4, "Staff members were courteous and always smiling."),
    ("r-16", 3, "Wifi bilkul kaam nahi kar raha tha, halanki khana accha tha."),
    ("r-17", 5, "Morning breakfast had great dosa and paratha, loved the dining area."),
    ("r-18", 4, "Front desk staff helped us with early check-in politely."),
    ("r-19", 4, "Saw a rainbow from the rooftop terrace after rain."),
]


async def main() -> None:
    settings = ServiceSettings()
    encoder = create_embedding_encoder(settings)
    llm_provider = create_llm_provider(settings)

    reviews = [
        ReviewInput(review_id=rid, hotel_id="hotel-eval", rating=rating, content=content)
        for rid, rating, content in SAMPLE_REVIEWS
    ]
    analysis = await analyze_hotel_corpus(
        hotel_id="hotel-eval",
        generation=1,
        watermark_seq=len(reviews),
        reviews=reviews,
        encoder=encoder,
        llm_provider=llm_provider,
        clustering_config=ClusteringConfig(
            min_reviews_for_analysis=settings.min_reviews_for_analysis
        ),
        llm_batch_size=settings.llm_batch_size,
    )
    print(json.dumps(analysis.model_dump(mode="json", by_alias=True), indent=2))


if __name__ == "__main__":
    asyncio.run(main())
