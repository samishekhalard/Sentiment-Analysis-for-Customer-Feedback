"""Generate 10,000 realistic customer reviews for sentiment analysis."""

import random
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

POSITIVE_TEMPLATES = {
    "Electronics": [
        "Amazing sound quality, the bass is incredible. Best headphones I've ever owned!",
        "Battery life exceeds expectations, lasted the whole week on a single charge.",
        "Setup was super easy and the device works flawlessly with all my other gadgets.",
        "Crystal clear display, colors are vibrant. Worth every penny spent on this TV.",
        "Fast charging is a game changer. Phone goes from 0 to 80% in 30 minutes.",
        "The camera quality blew me away. Photos look professional even in low light.",
        "Lightweight and powerful laptop. Handles video editing without breaking a sweat.",
        "Noise cancellation is top notch. I can't hear anything on my commute anymore.",
        "Smart home integration works perfectly. Alexa controls everything seamlessly.",
        "Excellent build quality, feels premium. The keyboard is a joy to type on.",
    ],
    "Clothing": [
        "Perfect fit and the fabric is so soft. I ordered three more in different colors.",
        "Great quality for the price. Looks exactly like the pictures on the website.",
        "The jacket kept me warm in freezing temperatures. Highly recommend for winter.",
        "Comfortable enough to wear all day. My new favorite pair of jeans.",
        "Beautiful dress, got so many compliments at the party. Shipping was fast too.",
        "The stitching is impeccable, you can tell this is well-made clothing.",
        "True to size and the color is even better in person. Love this brand!",
        "Breathable material perfect for summer. Doesn't wrinkle easily either.",
        "These running shoes are incredibly comfortable. No blisters even on long runs.",
        "Stylish and functional, the pockets are actually useful. Great everyday wear.",
    ],
    "Food": [
        "Best pizza I've ever had, will definitely come back. The crust is perfection.",
        "Fresh ingredients and amazing flavors. The pasta was cooked al dente perfectly.",
        "Delivery was fast and food arrived hot. The portion sizes are very generous.",
        "Incredible sushi, the fish is so fresh. This is now my go-to restaurant.",
        "The chocolate cake was heavenly. Rich flavor without being too sweet.",
        "Loved the spice level in the curry. Authentic taste that reminds me of home.",
        "Great coffee, smooth and rich. The pastries are freshly baked every morning.",
        "The burgers here are juicy and flavorful. Best burger joint in the city.",
        "Organic and locally sourced ingredients, you can taste the difference.",
        "The meal kit was easy to prepare and tasted like a restaurant meal.",
    ],
    "Hotel": [
        "Amazing view from the room, staff was very helpful and accommodating.",
        "Room was spotlessly clean and the bed was incredibly comfortable.",
        "Excellent location, walking distance to all major attractions downtown.",
        "The spa services were outstanding. Most relaxing weekend I've had in years.",
        "Breakfast buffet had an incredible selection. Something for every taste.",
        "Pool area was beautiful and well maintained. Kids loved the water slides.",
        "Concierge went above and beyond to get us dinner reservations. Five stars!",
        "Quiet and peaceful despite being in the city center. Slept like a baby.",
        "The suite was spacious and elegantly decorated. Felt like royalty.",
        "Check-in was seamless and they upgraded us for free. Will definitely return.",
    ],
    "Software": [
        "Intuitive interface, I was productive from day one. No learning curve at all.",
        "Customer support resolved my issue within minutes. Very impressed.",
        "Regular updates keep adding useful features. The devs really listen to feedback.",
        "Integrates perfectly with our existing tools. Saved our team hours every week.",
        "The automation features alone are worth the subscription price.",
        "Clean design and fast performance. No lag even with large datasets.",
        "Collaboration features are excellent. Our remote team communicates much better now.",
        "The mobile app works just as well as the desktop version. Great sync.",
        "Security features give us peace of mind. Two-factor auth and encryption built in.",
        "Best project management tool I've used. Kanban boards are customizable and smooth.",
    ],
}

NEGATIVE_TEMPLATES = {
    "Electronics": [
        "Battery life is terrible, died after 2 hours of normal use. Total waste of money.",
        "Screen cracked within a week of normal use. Build quality is unacceptable.",
        "Constant connectivity issues with Bluetooth. Can't stay paired for more than 5 minutes.",
        "Overheats during basic tasks. Had to return it before it damaged something.",
        "The software is buggy and crashes constantly. Updates made things worse.",
        "Speakers produce static noise at any volume. Clearly a manufacturing defect.",
        "Arrived with a dead pixel in the center of the screen. Quality control is non-existent.",
        "WiFi range is pathetic, can barely connect from the next room.",
        "Charger stopped working after a month. Cheaply made accessories.",
        "Misleading specs, actual performance is nowhere near what was advertised.",
    ],
    "Clothing": [
        "Fabric started pilling after one wash. Cheaply made, looks nothing like the photos.",
        "Sizing is completely off, ordered my usual size and it's way too small.",
        "Color faded after the first wash. The dye is clearly low quality.",
        "Zipper broke on the second day of wearing it. Not worth even half the price.",
        "Material is see-through and feels like paper. Very disappointing quality.",
        "Seams came apart after two weeks. Terrible stitching throughout.",
        "Shoes gave me blisters on the first wear. Zero comfort despite the padding claims.",
        "The jacket is not waterproof as advertised. Got soaked in light rain.",
        "Arrived with a stain and a small tear. Packaging was careless.",
        "Itchy material that irritates the skin. Had to stop wearing it immediately.",
    ],
    "Food": [
        "Food arrived cold and soggy. Waited over an hour for this disappointing meal.",
        "Found a hair in my soup. Absolutely disgusting, will never order again.",
        "Portions are tiny for the price. Left the restaurant still hungry.",
        "The meat was undercooked and tough. Sent it back twice and it was still bad.",
        "Stale bread and wilted salad. This place has gone seriously downhill.",
        "Got food poisoning after eating here. Spent the whole night sick.",
        "Bland and tasteless. No seasoning whatsoever. My home cooking is better.",
        "Wrong order delivered twice in a row. Customer service was rude about it.",
        "The restaurant was filthy. Tables were sticky and floor was dirty.",
        "Overpriced for what you get. A microwave meal would taste better.",
    ],
    "Hotel": [
        "Room smelled like smoke despite booking non-smoking. Housekeeping was terrible.",
        "Bed bugs found on the second night. Absolutely horrifying experience.",
        "Noisy AC unit kept us awake all night. Maintenance couldn't fix it.",
        "WiFi didn't work and front desk didn't care. Couldn't do any work.",
        "Bathroom was moldy and the shower had low water pressure. Unacceptable.",
        "Hidden fees everywhere. The final bill was double what I expected.",
        "Elevator was broken for three days. Had to climb 12 floors with luggage.",
        "Pool was closed for maintenance but not mentioned anywhere during booking.",
        "Rude staff at reception. Made us wait 45 minutes for check-in.",
        "Room wasn't ready at check-in time. Had to wait three extra hours.",
    ],
    "Software": [
        "Crashes constantly, waste of money. Lost all my work due to a bug.",
        "Customer support takes weeks to respond. Still waiting for a fix.",
        "The UI is confusing and unintuitive. Spent hours trying to find basic features.",
        "Subscription price doubled without warning. Predatory pricing practices.",
        "Sync issues between devices lose data. Can't trust it with important files.",
        "New update broke everything. Features that worked before are now missing.",
        "Extremely slow performance with large files. Freezes for minutes at a time.",
        "No offline mode available. Useless when traveling without internet.",
        "Export options are limited. Can't even export to standard formats like CSV.",
        "Privacy concerns, the app requests way too many unnecessary permissions.",
    ],
}

NEUTRAL_TEMPLATES = {
    "Electronics": [
        "Does what it says, nothing more nothing less. Average product for the price.",
        "Decent quality for a budget option. Don't expect premium features though.",
        "Works fine for basic use. Nothing special but gets the job done.",
        "Average battery life, about what you'd expect for this price range.",
        "Setup was straightforward. Performance is adequate for everyday tasks.",
    ],
    "Clothing": [
        "Fits okay, fabric is average. Not great but not bad for the price.",
        "It's a standard t-shirt. Nothing wrong with it but nothing impressive either.",
        "Decent quality for everyday wear. Wouldn't wear it to a special occasion.",
        "True to size but the material could be softer. It's acceptable.",
        "Average purchase, looks like the photo. Just a basic clothing item.",
    ],
    "Food": [
        "Food was okay, nothing memorable. Standard portion sizes for the price.",
        "Average restaurant experience. Not bad but wouldn't go out of my way to return.",
        "Delivery took the usual time. Food was room temperature when it arrived.",
        "Decent meal but overpriced for what you get. Tastes like any other place.",
        "Menu has variety but flavors are mediocre. Just a regular dining experience.",
    ],
    "Hotel": [
        "Room was basic but clean. Standard hotel experience, nothing to complain about.",
        "Average stay, the location was convenient but room was small.",
        "Check-in was normal. Room was as pictured. Breakfast was basic but included.",
        "Decent hotel for a business trip. Nothing fancy but acceptable.",
        "The hotel serves its purpose. Clean rooms but dated furniture.",
    ],
    "Software": [
        "Gets the job done but interface could be more modern. It's serviceable.",
        "Basic functionality works. Some advanced features are locked behind higher tiers.",
        "Average tool in its category. Does what it claims but nothing extraordinary.",
        "Decent for the price. There are better options but also much worse ones.",
        "Works fine most of the time. Occasional minor glitches but nothing critical.",
    ],
}


def generate_reviews(n: int = 10000, seed: int = 42) -> pd.DataFrame:
    """Generate n realistic customer reviews with metadata."""
    random.seed(seed)
    categories = ["Electronics", "Clothing", "Food", "Hotel", "Software"]
    end_date = datetime(2026, 4, 1)
    start_date = end_date - timedelta(days=730)

    records = []
    for _ in range(n):
        # Realistic distribution: 60% positive, 20% negative, 20% neutral
        roll = random.random()
        if roll < 0.60:
            sentiment = "positive"
            rating = random.choice([4, 4, 4, 5, 5, 5, 5])
        elif roll < 0.80:
            sentiment = "negative"
            rating = random.choice([1, 1, 1, 2, 2])
        else:
            sentiment = "neutral"
            rating = 3

        category = random.choice(categories)

        if sentiment == "positive":
            text = random.choice(POSITIVE_TEMPLATES[category])
        elif sentiment == "negative":
            text = random.choice(NEGATIVE_TEMPLATES[category])
        else:
            text = random.choice(NEUTRAL_TEMPLATES[category])

        # Add natural variation
        variations = [
            "",
            " Overall, I'm satisfied.",
            " Would recommend to friends.",
            " Not sure I'd buy again.",
            " We'll see how it holds up.",
            " The price was reasonable.",
            " Shipping was quick.",
            " Took a while to arrive.",
        ]
        text += random.choice(variations)

        date = start_date + timedelta(days=random.randint(0, 730))
        helpful = int(random.expovariate(0.02)) if random.random() > 0.5 else 0
        helpful = min(helpful, 500)

        records.append({
            "review_text": text,
            "rating": rating,
            "sentiment": sentiment,
            "category": category,
            "date": date.strftime("%Y-%m-%d"),
            "helpful_votes": helpful,
            "verified_purchase": random.random() > 0.2,
            "response_time_hours": random.randint(1, 168),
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
