from rag.generate.citation import is_refusal, parse_citations
from rag.types import Hit, RetrievedContext


def _ctx(chunks):
    return RetrievedContext(hits=[Hit(chunk=c, score=1.0) for c in chunks[:3]], query="q")


def test_parse_valid_and_invalid(chunks):
    ctx = _ctx(chunks)
    text = "结论：[片段1]；依据：[片段2]；乱引：[片段9]"
    cites = parse_citations(text, ctx)
    assert [c.index for c in cites] == [1, 2, 9]
    assert [c.valid for c in cites] == [True, True, False]
    assert cites[2].chunk_id == ""


def test_parse_dedupes(chunks):
    ctx = _ctx(chunks)
    cites = parse_citations("A[片段1] B[片段1] C[片段 2]", ctx)
    assert len(cites) == 2


def test_parse_empty_text(chunks):
    assert parse_citations("没有引用", _ctx(chunks)) == []


def test_is_refusal():
    assert is_refusal("根据现有资料无法回答")
    assert is_refusal("根据现有资料无法回答。")
    assert not is_refusal("根据《民法典》第585条，违约金过高可以请求适当减少。[片段1]")


def test_mixed_valid_and_invalid(chunks):
    """一个合法引用 + 一个越界引用：前者 valid，后者必须被标 invalid。

    这条防的是"模型编造编号"：它可能写 [片段99]，但本次只检索到 3 条。
    解析层必须把它标成 invalid，否则前端会展示一个不存在的出处。
    """
    ctx = _ctx(chunks)  # 只有 3 条
    cites = parse_citations("A[片段1] B[片段99]", ctx)
    assert len(cites) == 2
    assert cites[0].valid is True
    assert cites[1].valid is False
    assert cites[1].chunk_id == ""
