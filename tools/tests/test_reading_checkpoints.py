import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reading_checkpoints import checkpoints, check_pair


class ReadingCheckpointsTest(unittest.TestCase):
    def test_navigation_is_not_a_checkpoint(self):
        with self.assertRaisesRegex(ValueError, "no reading checkpoints"):
            checkpoints("| 33.1 Title | 1 | [link](concept.md) |", 33)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            checkpoints("| 33.1 Title | 1 | Why? | |", 33)

    def test_bilingual_columns_and_order(self):
        zh = checkpoints("| 30.1 标题 | 2 | 为什么 | 检查 |", 30)
        for pages in ("1", "1 | 2"):
            en = checkpoints(f"| 30.1 Title | {pages} | Why? | Check |", 30, english=True)
            check_pair(30, zh, en)
            self.assertEqual(("1", "Why?"), (en[0]["pages"], en[0]["question"]))
            with self.assertRaisesRegex(ValueError, "mismatch"):
                check_pair(30, zh, [dict(en[0], section="30.2 Title")])

    def test_preface(self):
        rows = checkpoints("| --- | --- | --- |\n| 1 | Focus | Explain |", 0, english=True)
        self.assertEqual(["Explain"], [row["check"] for row in rows])
