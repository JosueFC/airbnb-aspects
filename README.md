# Airbnb aspect-based sentiment

Aspect-based sentiment extraction for Airbnb reviews (Mexico City, New Orleans), comparing an
open-weight LLM teacher with a small distilled encoder. Budget: $0.

Status: scaffold only. See `docs/log.md` for decisions and `docs/ideas.md` for deferred ideas.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
make test
make lint
```

The `[ml]` extra (torch, transformers, ...) is installed later: `pip install -e ".[ml]"`.

## Data

Inside Airbnb `reviews.csv.gz` and `listings.csv.gz` (CC BY 4.0). Place under `data/raw/<city>/`.
`data/` is never committed.
