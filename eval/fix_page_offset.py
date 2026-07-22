"""One-off fix for qa_set.json's page labels.

The document's printed page numbers only match PyMuPDF's physical page
count up through page 19. A 2-page landscape table (physical pages 20-21)
duplicates the printed numbers "18" and "19" already used by the portrait
pages before it, so from physical page 22 onward the printed number runs
2 behind the physical one. Confirmed by manually checking pages 18/19/20/21
and again at 54/56, 56/58.

So:
  - printed page <= 17: no change
  - printed page 18 or 19: ambiguous (duplicated) -- resolved case by case
    below by matching the two affected questions directly, since the page
    number alone can't disambiguate which physical page was meant
  - printed page >= 20: physical = printed + 2
"""

import json
from pathlib import Path

path = Path("eval/qa_set.json")
qa_set = json.loads(path.read_text())

# The two entries whose "18"/"19" label actually meant the landscape table
# pages (physical 20-21), not the portrature pages before it -- confirmed
# by checking the document directly.
AMBIGUOUS_FIXES = {
    "How many tree species must a management unit contain to qualify for Biodiversity Level I (indicator B01), and what is the maximum cover allowed for the dominating species?": [20, 21],
    "What percentage of trees planted and maintained in a management unit must represent endangered or near-threatened IUCN species to satisfy indicator B10 (Level III)?": [21],
}

for item in qa_set:
    if item["question"] in AMBIGUOUS_FIXES:
        item["relevant_pages"] = AMBIGUOUS_FIXES[item["question"]]
    else:
        item["relevant_pages"] = [
            p if p <= 19 else p + 2
            for p in item["relevant_pages"]
        ]

path.write_text(json.dumps(qa_set, indent=2) + "\n")
print(f"Updated {len(qa_set)} entries.")
