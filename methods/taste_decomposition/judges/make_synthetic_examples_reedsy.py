#!/usr/bin/env python3
"""Example rows of reedsy_contest for the package's self-test. Reedsy's human stories are not redistributed, so the two rows are
written for this purpose (2026-12-10, not from the corpus) and rendered by the task's own item builder. -> examples/reedsy_contest.jsonl"""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import judge as J
ROWS = [
    ("Write a story about someone who returns to a place they swore they would never see again.",
     "The ferry still smelled of diesel and wet rope. Marta stood at the rail with her brother's ashes in a biscuit tin, because the urn had cost "
     "more than the ticket, and watched the island come up out of the fog the way a bruise comes up, slowly and then all at once.\n\n"
     "She had left at seventeen with a duffel bag and a promise shouted across the harbor. Thirty-one years. The cannery was a boutique hotel now. "
     "The church had a new roof. The bench where their mother used to gut mackerel was gone, and in its place somebody had bolted down a plaque that "
     "thanked a bank.\n\n\"You're Pell's girl,\" said the man who took her line, though she had not thrown one in three decades. He was old enough to "
     "be wrong about most things, but not that.\n\n\"I was,\" she said.\n\nHe looked at the tin. He did not ask. He pointed up the hill, toward the "
     "house with the blue door, which was no longer blue. \"Tide's out till four,\" he said. \"If you mean to do it off the point.\"\n\n"
     "She had meant to do it quickly and be on the evening boat. Instead she walked the long way, past the school, past the wall where Danny had "
     "carved both their names with a fish knife, and found that the letters were still there, shallow, furred with lichen, and that her own name "
     "was spelled wrong, the way he had always spelled it.\n\nShe laughed until the tin rattled. Then she sat down on the wall and waited for the tide."),
    ("Write a story in which a character finds a letter that was never sent.",
     "The letter was in the lining of the coat, which is the only reason it survived the estate sale. I bought the coat for eleven dollars. "
     "I found the letter in March, when the pocket finally gave up and my keys fell through to the hem.\n\nIt was addressed to a Mr. A. Okafor, "
     "in a city I have never visited, and it was sealed, and it was stamped, and the stamp was forty years out of date. I know I should not have "
     "opened it. I opened it.\n\n\"Dear Abel,\" it said. \"I am not coming. I have written this four times and each time I find a reason to be kind "
     "about it, and there is not a kind way. I am not coming, and it is not your fault, and I will think of the lake every day.\"\n\n"
     "That was all. No signature. The handwriting leaned hard to the right, like someone walking into wind.\n\nI looked him up. It took an evening. "
     "He was eighty-three and ran a repair shop for clocks, and his photograph on the shop's page showed a man squinting at something very small.\n\n"
     "I put the letter in a new envelope. I took it out again. I thought about what forty years of not knowing does to a person, and what one page "
     "of knowing might do, and I could not make the sum come out.\n\nIn the end I mailed him the coat. I left the letter where I found it. "
     "It seemed to me that whoever she was, she had already decided what to do with it, and that the pocket had only been slow."),
]
item = J._pe("tasks2").get("reedsy_contest")["item"]
with open(J.F("reedsy_contest", "examples"), "w") as f:
    for k, (prompt, story) in enumerate(ROWS):
        f.write(json.dumps(dict(id=f"synthetic{k + 1}", **item({"prompt": prompt}, story))) + "\n")
print("EXAMPLES_OK reedsy_contest (synthetic):", [json.loads(l)["id"] for l in open(J.F("reedsy_contest", "examples"))])
