"""Same page-offset correction as fix_page_offset.py, applied to the
human-written reference answer key instead of qa_set.json (it was created
separately and never went through the original fix).
"""

import json
from pathlib import Path

path = Path("eval/qa_answers -- not seen by model.json")
qa_answers = json.loads(path.read_text())

AMBIGUOUS_FIXES = {
    "How many tree species must a management unit contain to qualify for Biodiversity Level I (indicator B01), and what is the maximum cover allowed for the dominating species?": [20, 21],
    "What percentage of trees planted and maintained in a management unit must represent endangered or near-threatened IUCN species to satisfy indicator B10 (Level III)?": [21],
}

for item in qa_answers:
    if item["question"] in AMBIGUOUS_FIXES:
        item["relevant_pages"] = AMBIGUOUS_FIXES[item["question"]]
    else:
        item["relevant_pages"] = [
            p if p <= 19 else p + 2
            for p in item["relevant_pages"]
        ]

path.write_text(json.dumps(qa_answers, indent=2) + "\n")
print(f"Updated {len(qa_answers)} entries.")
