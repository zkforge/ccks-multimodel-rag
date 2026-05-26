import unittest

from src.embedding.embedder import table_html_to_text


class TableHtmlToTextTest(unittest.TestCase):
    def test_extracts_rows_and_cells_as_tsv(self) -> None:
        html = (
            "<table>"
            "<tr><th>项目</th><th>数值</th></tr>"
            "<tr><td>申请日&nbsp;</td><td>2001.5.25</td></tr>"
            "</table>"
        )

        self.assertEqual(
            table_html_to_text(html),
            "项目\t数值\n申请日\t2001.5.25",
        )

    def test_returns_empty_string_for_table_without_cells(self) -> None:
        self.assertEqual(table_html_to_text("<table><tr></tr></table>"), "")


if __name__ == "__main__":
    unittest.main()
