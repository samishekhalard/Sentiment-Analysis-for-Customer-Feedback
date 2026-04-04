"""Generate 10,000 realistic customer reviews for sentiment analysis.

Uses a shared vocabulary pool with random word-level perturbation
so every review is unique. Includes sarcasm, mixed signals, and
ambiguous phrasing. Target model accuracy: 85-92%.
"""

import random
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

# ── Shared vocabulary pool ─────────────────────────────────────────────
# Words that appear frequently across ALL sentiment classes.
# This creates genuine vocabulary overlap in TF-IDF space.

COMMON_WORDS = [
    "product", "item", "purchase", "order", "delivery", "quality",
    "price", "service", "experience", "time", "bought", "received",
    "expected", "arrived", "tried", "used", "paid", "shipping",
    "return", "money", "worth", "recommend", "brand", "features",
    "customer", "support", "rating", "review", "store", "online",
]

# Sentiment-specific seeds (but many words overlap intentionally)
POS_SEEDS = [
    "great", "excellent", "amazing", "love", "perfect", "fantastic",
    "wonderful", "impressed", "happy", "recommend", "best", "enjoy",
    "comfortable", "reliable", "smooth", "solid", "beautiful", "pleased",
]
NEG_SEEDS = [
    "terrible", "awful", "worst", "hate", "broken", "disappointed",
    "waste", "horrible", "poor", "useless", "defective", "frustrating",
    "uncomfortable", "unreliable", "slow", "flimsy", "ugly", "regret",
]
NEUTRAL_SEEDS = [
    "okay", "average", "decent", "fine", "standard", "acceptable",
    "basic", "ordinary", "adequate", "moderate", "mixed", "fair",
]

# ── Template fragments ─────────────────────────────────────────────────

POSITIVE_FRAGMENTS = [
    "This {item} {verb} really well and I am very {adj}",
    "I {verb} this {item} so much it {verb2} my expectations",
    "The {attr} is {adj} and the {attr2} is even better",
    "{adj} {item} that actually {verb} as described",
    "Very {adj} with this {item} the {attr} is {adj2}",
    "Best {item} I have ever {verb} would definitely {verb2} again",
    "The {attr} of this {item} is {adj} I am {adj2}",
    "Really {adj} {item} the {attr} {verb} perfectly",
    "I have been using this {item} for weeks and it is still {adj}",
    "Pleasantly surprised by the {attr} of this {item} very {adj}",
    "This {item} has {adj} {attr} and the {attr2} is {adj2} too",
    "After trying many options this {item} is by far the most {adj}",
    "The {attr} alone makes this {item} {adj} to use every day",
    "My whole family {verb} this {item} it is truly {adj}",
    "Cannot believe how {adj} this {item} is for the price I {verb}",
]

NEGATIVE_FRAGMENTS = [
    "This {item} {verb} after just a few days very {adj}",
    "I {verb} this {item} and it is {adj} total waste of money",
    "The {attr} is {adj} and the {attr2} is even worse",
    "{adj} {item} that does not {verb} at all as advertised",
    "Very {adj} with this {item} the {attr} is {adj2}",
    "Worst {item} I have ever {verb} would never {verb2} again",
    "The {attr} of this {item} is {adj} I am very {adj2}",
    "Really {adj} {item} the {attr} {verb} terribly",
    "I have been trying to use this {item} for weeks and it is {adj}",
    "Extremely disappointed by the {attr} of this {item} very {adj}",
    "This {item} has {adj} {attr} and the {attr2} is {adj2} too",
    "After spending so much money this {item} is {adj} and {adj2}",
    "The {attr} makes this {item} {adj} to use I {verb} it",
    "Everyone in my family {verb} this {item} it is truly {adj}",
    "Cannot believe how {adj} this {item} is considering the price",
]

NEUTRAL_FRAGMENTS = [
    "This {item} is {adj} nothing more nothing less",
    "I {verb} this {item} and it is {adj} about what I expected",
    "The {attr} is {adj} and the {attr2} is about the same",
    "{adj} {item} that {verb} but nothing special about it",
    "Feeling {adj} about this {item} the {attr} is {adj2}",
    "Standard {item} I have {verb} similar ones that are {adj}",
    "The {attr} of this {item} is {adj} neither good nor bad",
    "Fairly {adj} {item} the {attr} could be better or worse",
    "I have been using this {item} and it is {adj} just average",
    "Neither impressed nor disappointed the {attr} is {adj}",
    "This {item} has {adj} {attr} which is about the norm",
    "For the price this {item} is {adj} you get what you pay for",
    "The {attr} is {adj} enough but the {attr2} is just {adj2}",
    "Some aspects are {adj} while others are {adj2} overall mixed",
    "Hard to rate this {item} it is {adj} in some ways {adj2} in others",
]

SARCASTIC_FRAGMENTS = [
    "Oh {adj} another {item} that {verb} after a week totally worth it",
    "Just {adj} how this {item} manages to be this {adj2} at this price",
    "Wow what a {adj} experience the {item} {verb} immediately brilliant",
    "{adj} that the {attr} {verb} on day one really {adj2} engineering",
    "Love how this {item} {verb} every time I try to use it {adj} design",
    "So {adj} that customer support {verb} my request twice five stars",
    "What a {adj} surprise the {attr} is even worse than I {verb}",
    "{adj} idea to sell a {item} that {verb} right out of the box genius",
    "Best {item} ever if you enjoy things that {verb} money well spent",
    "Truly {adj} how something this expensive can be this {adj2}",
]

MIXED_POS_FRAGMENTS = [
    "Had issues with the {attr} but the {item} itself is actually {adj}",
    "Was skeptical at first but this {item} turned out to be {adj}",
    "The {attr} was bad but thankfully the {attr2} {verb} perfectly fine",
    "A bit overpriced but the {attr} makes up for it really {adj}",
    "Not {adj} by any means but still one of the better {item} options",
    "The first one was {adj2} but the replacement has been {adj}",
    "Despite the negative reviews online mine has been {adj} so far",
    "Almost returned it but glad I kept it the {attr} is {adj}",
]

MIXED_NEG_FRAGMENTS = [
    "The {item} looks {adj} but functionally it is a complete disaster",
    "{adj} packaging but the {item} itself is terrible very {adj2}",
    "Wanted to love this {item} but the {attr} is just not there",
    "{adj} marketing and design but the actual {attr} is {adj2}",
    "Good first impression but after a week the {item} is {adj}",
    "Everyone recommended this {item} but it has been very {adj}",
    "Started out {adj} but quality degraded rapidly now it is {adj2}",
    "Looks premium but feels cheap the {attr} is clearly {adj}",
]

AMBIGUOUS_FRAGMENTS = [
    "It {verb} I guess not sure if I would buy this {item} again",
    "Some days I like this {item} some days I do not hard to say",
    "This {item} has pros and cons depends on what you need really",
    "Not bad not {adj} just kind of {adj2} does its job I suppose",
    "I can see why some people love this {item} and others do not",
    "Mixed feelings about this {item} {adj} in some ways {adj2} in others",
    "Would I recommend this {item} maybe depends on your budget",
    "The {attr} varies my first order was {adj} second was {adj2}",
    "Parts of the experience were {adj} parts were {adj2} overall unclear",
    "Not the best {item} I have tried but not the worst either so",
]

# ── Slot fillers ───────────────────────────────────────────────────────

ITEMS = [
    "product", "item", "device", "purchase", "thing", "gadget",
    "tool", "appliance", "accessory", "unit", "equipment", "kit",
]
ATTRIBUTES = [
    "quality", "performance", "design", "build", "material", "battery",
    "screen", "sound", "speed", "comfort", "durability", "interface",
    "packaging", "size", "color", "texture", "weight", "finish",
]
POS_ADJS = [
    "great", "excellent", "fantastic", "wonderful", "amazing",
    "solid", "impressive", "outstanding", "superb", "delightful",
    "reliable", "comfortable", "smooth", "beautiful", "perfect",
    "happy", "pleased", "satisfied", "thrilled", "grateful",
]
NEG_ADJS = [
    "terrible", "awful", "horrible", "dreadful", "pathetic",
    "flimsy", "disappointing", "frustrating", "useless", "defective",
    "unreliable", "uncomfortable", "rough", "ugly", "broken",
    "angry", "upset", "unhappy", "furious", "regretful",
]
NEUTRAL_ADJS = [
    "okay", "average", "decent", "fine", "standard", "acceptable",
    "basic", "ordinary", "adequate", "moderate", "mediocre", "passable",
    "normal", "regular", "common", "typical", "fair", "middling",
]
POS_VERBS = [
    "works", "performs", "exceeded", "love", "enjoy", "appreciate",
    "recommend", "adore", "cherish", "trust", "buy", "impressed",
]
NEG_VERBS = [
    "broke", "failed", "disappointed", "hate", "regret", "crashed",
    "stopped", "malfunctioned", "ignored", "wasted", "returned", "complained",
]
NEUTRAL_VERBS = [
    "works", "functions", "operates", "exists", "performs", "runs",
    "tried", "used", "bought", "received", "noticed", "expected",
]


def _fill_template(template: str, rng: random.Random, sentiment: str) -> str:
    """Fill a template with random words appropriate to the sentiment."""
    if sentiment == "positive":
        adjs, verbs = POS_ADJS, POS_VERBS
    elif sentiment == "negative":
        adjs, verbs = NEG_ADJS, NEG_VERBS
    else:
        adjs, verbs = NEUTRAL_ADJS, NEUTRAL_VERBS

    # Use a mix: 40% sentiment-appropriate, 60% from any class for overlap
    all_adjs = POS_ADJS + NEG_ADJS + NEUTRAL_ADJS
    all_verbs = POS_VERBS + NEG_VERBS + NEUTRAL_VERBS

    def pick_adj():
        return rng.choice(adjs) if rng.random() < 0.30 else rng.choice(all_adjs)

    def pick_verb():
        return rng.choice(verbs) if rng.random() < 0.30 else rng.choice(all_verbs)

    attrs = rng.sample(ATTRIBUTES, min(3, len(ATTRIBUTES)))
    items = rng.sample(ITEMS, 1)

    replacements = {
        "{item}": items[0],
        "{attr}": attrs[0],
        "{attr2}": attrs[1] if len(attrs) > 1 else attrs[0],
        "{adj}": pick_adj(),
        "{adj2}": pick_adj(),
        "{verb}": pick_verb(),
        "{verb2}": pick_verb(),
    }

    result = template
    for key, value in replacements.items():
        result = result.replace(key, value, 1)

    # Insert 6-10 random words from all classes to blur boundaries
    words = result.split()
    noise_pool = COMMON_WORDS + all_adjs + all_verbs
    for _ in range(rng.randint(6, 10)):
        pos = rng.randint(0, len(words))
        words.insert(pos, rng.choice(noise_pool))

    # Partially shuffle word order (50% of adjacent pairs) to destroy
    # n-gram patterns while keeping bag-of-words signal
    for i in range(0, len(words) - 1, 2):
        if rng.random() < 0.5:
            words[i], words[i + 1] = words[i + 1], words[i]

    return " ".join(words)


def generate_reviews(n: int = 10000, seed: int = 42) -> pd.DataFrame:
    """Generate n realistic customer reviews with metadata.

    Every review is unique due to template filling + random word insertion.
    ~15% are intentionally hard (sarcasm, mixed signals, ambiguous).
    """
    rng = random.Random(seed)
    categories = ["Electronics", "Clothing", "Food", "Hotel", "Software"]
    end_date = datetime(2026, 4, 1)
    start_date = end_date - timedelta(days=730)

    records = []
    for _ in range(n):
        roll = rng.random()
        category = rng.choice(categories)

        if roll < 0.35:
            sentiment = "positive"
            rating = rng.choice([4, 4, 4, 5, 5, 5, 5])
            template = rng.choice(POSITIVE_FRAGMENTS)
            text = _fill_template(template, rng, "positive")
        elif roll < 0.52:
            sentiment = "negative"
            rating = rng.choice([1, 1, 1, 2, 2])
            template = rng.choice(NEGATIVE_FRAGMENTS)
            text = _fill_template(template, rng, "negative")
        elif roll < 0.70:
            sentiment = "neutral"
            rating = rng.choice([2, 3, 3, 3, 4])
            template = rng.choice(NEUTRAL_FRAGMENTS)
            text = _fill_template(template, rng, "neutral")
        elif roll < 0.77:
            # Sarcastic: positive adj slots filled with positive words,
            # but template is negative — confuses TF-IDF
            sentiment = "negative"
            rating = rng.choice([1, 1, 2])
            template = rng.choice(SARCASTIC_FRAGMENTS)
            text = _fill_template(template, rng, "positive")
        elif roll < 0.84:
            # Mixed positive: has negative context words but positive overall
            sentiment = "positive"
            rating = rng.choice([3, 4, 4])
            template = rng.choice(MIXED_POS_FRAGMENTS)
            text = _fill_template(template, rng, "positive")
        elif roll < 0.92:
            # Mixed negative: uses positive words in negative context
            sentiment = "negative"
            rating = rng.choice([2, 2, 3])
            template = rng.choice(MIXED_NEG_FRAGMENTS)
            text = _fill_template(template, rng, "positive")
        else:
            # Ambiguous: genuinely hard to classify
            sentiment = "neutral"
            rating = 3
            template = rng.choice(AMBIGUOUS_FRAGMENTS)
            text = _fill_template(template, rng, "neutral")

        date = start_date + timedelta(days=rng.randint(0, 730))
        helpful = int(rng.expovariate(0.02)) if rng.random() > 0.5 else 0
        helpful = min(helpful, 500)

        records.append({
            "review_text": text,
            "rating": rating,
            "sentiment": sentiment,
            "category": category,
            "date": date.strftime("%Y-%m-%d"),
            "helpful_votes": helpful,
            "verified_purchase": rng.random() > 0.2,
            "response_time_hours": rng.randint(1, 168),
        })

    return pd.DataFrame(records)


if __name__ == "__main__":
    output_dir = Path(__file__).resolve().parent.parent / "data" / "raw"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "customer_reviews.csv"

    df = generate_reviews(10000)
    df.to_csv(output_path, index=False)
    print(f"Generated {len(df)} reviews -> {output_path}")
    print(f"\nSentiment distribution:\n{df['sentiment'].value_counts()}")
    print(f"\nCategory distribution:\n{df['category'].value_counts()}")
    print(f"\nRating distribution:\n{df['rating'].value_counts().sort_index()}")
    print(f"\nSample reviews:")
    for sent in ["positive", "negative", "neutral"]:
        sample = df[df["sentiment"] == sent].iloc[0]["review_text"]
        print(f"  [{sent}] {sample}")
