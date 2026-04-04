# Raw Data

This directory contains raw customer review data.

## Generating Data

Run the data generator to create 10,000 synthetic customer reviews:

```bash
python scripts/generate_data.py
```

This creates `customer_reviews.csv` with columns:
- `review_text` — Customer review text
- `rating` — 1-5 star rating
- `sentiment` — positive / negative / neutral
- `category` — Electronics / Clothing / Food / Hotel / Software
- `date` — Review date (last 2 years)
- `helpful_votes` — Number of helpful votes (0-500)
- `verified_purchase` — Whether the purchase was verified
- `response_time_hours` — Business response time (1-168 hours)

**Note:** The CSV file is not committed to git (see `.gitignore`).
