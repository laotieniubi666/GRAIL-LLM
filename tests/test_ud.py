from pathlib import Path

from grail_llm.ud import extract_contexts, parse_conllu


def test_parse_and_extract(tmp_path: Path) -> None:
    sample = """# sent_id = s1
# text = 我在北京学习。
1\t我\t我\tPRON\t_\t_\t4\tnsubj\t_\t_
2\t在\t在\tADP\t_\t_\t3\tcase\t_\t_
3\t北京\t北京\tPROPN\t_\t_\t4\tobl\t_\t_
4\t学习\t学习\tVERB\t_\t_\t0\troot\t_\t_
5\t。\t。\tPUNCT\t_\t_\t4\tpunct\t_\t_

"""
    path = tmp_path / "zh_demo-ud-test.conllu"
    path.write_text(sample, encoding="utf-8")
    parsed = list(parse_conllu(path))
    assert len(parsed) == 1
    rows = extract_contexts([path], "demo", "native", ["在"])
    assert len(rows) == 1
    assert rows[0].target_norm == "在"
    assert rows[0].head_form == "北京"
    assert rows[0].split == "test"
