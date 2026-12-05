# Labeling guide (DRAFT)

Hand-labeling guide for the gold set (about 120 reviews per city). Every rule below is a
first draft written to be edited: confirm, change or delete each one before you label.
Aspects and labels come from `src/aspects/schema.py`; if they change there, change them here.

## How to use this guide

- Each review gets exactly one label per aspect, all nine aspects, nothing left blank.
- Labels: `absent`, `positive`, `negative`, `mixed`.
- Reviews are in Spanish or English (some mixed). Judge the meaning, not the language.
- Never fill gold labels by model or script. Labels are yours.
- This repo is public: in the edge-case slots write the `review_id` and your reasoning,
  never the review text.
- Find candidate examples with `python scripts/sample_examples.py --config configs/<city>.yaml`.

## General rules (DRAFT)

- `absent`: the review says nothing about the aspect. A bare mention with no judgment
  ("there is wifi") is also `absent`.
- `positive`: the reviewer expresses satisfaction with the aspect, even briefly.
- `negative`: the reviewer expresses a problem or dissatisfaction, even a small or
  already-resolved one. A polite review can still be `negative` for an aspect
  ("lovely host, but the wifi never worked" is `negative` for wifi).
- `mixed`: both satisfaction and dissatisfaction about the same aspect in one review.
- Label each aspect on its own. An overall-positive review says nothing about any aspect
  unless that aspect is mentioned.
- Sarcasm and understatement: label the intended meaning.
- Open questions are listed at the end and should become decision notes in `docs/decisions/`.

## cleanliness

Definition: how clean and hygienic the unit is (dirt, smells, pests, linens, bathroom, kitchen).

- positive: says the place was clean, spotless, fresh.
- negative: dirt, smells, pests, stains, dirty linens or towels.
- mixed: some areas clean and others dirty, or dirty at arrival then cleaned.
- absent: no mention of cleanliness.

Edge cases:
1. review_id: _____ label: _____ why: _____
2. review_id: _____ label: _____ why: _____
3. review_id: _____ label: _____ why: _____

## check_in

Definition: arrival and entry: key handover, lockbox or door code, access instructions, waiting.

- positive: easy, smooth or well-explained check-in or check-out.
- negative: confusing instructions, lockbox or code problems, long waits, hard to get in.
- mixed: some parts easy and others problematic.
- absent: no mention of arrival or entry.

Edge cases:
1. review_id: _____ label: _____ why: _____
2. review_id: _____ label: _____ why: _____
3. review_id: _____ label: _____ why: _____

## noise

Definition: how noisy or quiet the unit is, from street, neighbours, building or the unit itself.

- positive: quiet, peaceful, slept well.
- negative: noise from the street, neighbours, building, music or construction.
- mixed: quiet at some times or in some rooms and noisy at others.
- absent: no mention of noise or quiet.

Edge cases:
1. review_id: _____ label: _____ why: _____
2. review_id: _____ label: _____ why: _____
3. review_id: _____ label: _____ why: _____

## wifi

Definition: internet and wifi: availability, speed, reliability, working remotely.

- positive: wifi worked well or was fast.
- negative: slow, unreliable, missing or not working.
- mixed: worked at some times or places and not at others.
- absent: no mention of internet.

Edge cases:
1. review_id: _____ label: _____ why: _____
2. review_id: _____ label: _____ why: _____
3. review_id: _____ label: _____ why: _____

## listing_accuracy

Definition: how well the real place matches the listing: photos, description, promised amenities, size.

- positive: matches the photos or description ("as pictured", "tal como en las fotos").
- negative: misleading, outdated or missing promised features.
- mixed: matches in some respects and not in others.
- absent: no comparison with the listing.

Edge cases:
1. review_id: _____ label: _____ why: _____
2. review_id: _____ label: _____ why: _____
3. review_id: _____ label: _____ why: _____

## host_responsiveness

Definition: how quickly and helpfully the host or host's team answers messages and solves problems.

- positive: fast, helpful, attentive communication.
- negative: slow, unhelpful or no answers; problems left unresolved.
- mixed: fast on some matters and slow on others, or responsive but unhelpful.
- absent: no mention of host communication or help.

Edge cases:
1. review_id: _____ label: _____ why: _____
2. review_id: _____ label: _____ why: _____
3. review_id: _____ label: _____ why: _____

## climate_comfort

Definition: thermal and air comfort: heat, cold, AC, heating, fans, ventilation, humidity.

- positive: comfortable temperature, working AC or heating.
- negative: too hot or cold, broken AC or heating, stuffy, humid.
- mixed: comfortable in some conditions or rooms and not in others.
- absent: no mention of temperature or air.

Edge cases:
1. review_id: _____ label: _____ why: _____
2. review_id: _____ label: _____ why: _____
3. review_id: _____ label: _____ why: _____

## location

Definition: where the place is: neighbourhood, transport, food and sights nearby, walkability.

- positive: great or convenient location, close to what the reviewer wanted.
- negative: far, inconvenient, or an area the reviewer disliked.
- mixed: convenient in some ways and not in others.
- absent: no mention of location or surroundings.

Edge cases:
1. review_id: _____ label: _____ why: _____
2. review_id: _____ label: _____ why: _____
3. review_id: _____ label: _____ why: _____

## value

Definition: whether the price was fair for what the reviewer got.

- positive: good value, cheap for what it is, worth it.
- negative: overpriced, not worth it, unexpected fees.
- mixed: good value in some respects and poor in others.
- absent: no mention of price or value.

Edge cases:
1. review_id: _____ label: _____ why: _____
2. review_id: _____ label: _____ why: _____
3. review_id: _____ label: _____ why: _____

## Open questions (decide, then record in `docs/decisions/`)

- Is neighbourhood safety part of `location`, or out of scope (`absent`)?
- Is hot water or a broken water heater `climate_comfort`, or out of scope?
- Is a problem the host fixed quickly `negative` or `mixed` for that aspect?
- Does an aspect mentioned only in a comparison ("quieter than my last stay") count?
- Do host-related complaints about cleaning or check-in also count for `host_responsiveness`?
