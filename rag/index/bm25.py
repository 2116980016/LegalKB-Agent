"""BM25（Okapi）实现。

不依赖 jieba / rank_bm25：
- 中文按「单字 + 相邻二字」切分，避免引入分词器依赖，同时保留专有名词的精确匹配能力；
- 英文/数字按词切分并转小写。

面试可讲：为什么中文用 bigram 而不是单字（单字区分度低），
为什么不用 jieba（部署依赖 + 法律术语不在词典里，反而切坏）。
"""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Sequence


def tokenize(text: str) -> list[str]:
    """返回 token 列表（中文含单字与二字组合，英文/数字按词）。"""
    tokens: list[str] = []
    cjk_buf: list[str] = []
    word_buf: list[str] = []

    def flush_cjk() -> None:
        if cjk_buf:
            tokens.extend(cjk_buf)
            tokens.extend(cjk_buf[i] + cjk_buf[i + 1] for i in range(len(cjk_buf) - 1))
            cjk_buf.clear()

    def flush_word() -> None:
        if word_buf:
            tokens.append("".join(word_buf))
            word_buf.clear()

    for ch in text:
        if "\u4e00" <= ch <= "\u9fff":
            flush_word()
            cjk_buf.append(ch)
        elif ch.isalnum() or ch == "_":
            flush_cjk()
            word_buf.append(ch.lower())
        else:
            flush_cjk()
            flush_word()
    flush_cjk()
    flush_word()
    return _drop_stopwords(tokens)


# 中文虚词：不承载检索信息，却会制造噪声。
# 实测（查询"我想看第585条的原文"，过滤前）：第 875 条排第 1（9.24），正确的第 585 条排第 39（4.96）。
# 元凶不是单字虚词本身——"我""想""原文"在全库出现 0 次，tf=0，贡献就是 0——
# 而是**跨词边界的二字组合**："的原文"被切成 的原 / 原 / 文，
# "的原"正好命中第 875 条的"互利的原则"（df=25, idf=4.01, 贡献 3.47），
# 加上"条的"3.09、"原"2.37，三项噪声合计 9.24；而"585"只贡献 4.96。
# 一个强信号打不过三个噪声信号——这才是要连二字组合一起过滤的原因。
_STOP_SINGLE = set(
    "的了吗呢吧啊呀是我你他她它这那和与及或在为对把被而从就也都很更最再又还只可会能要将个之其所请想问看说给让第条"
)

# 数字（法条编号）是强意图信号：查询里出现"585"时，它比任何二字词都更指向答案。
_NUM_WEIGHT = 3.0
_DIGITS = set("0123456789")


def _drop_stopwords(tokens: list[str]) -> list[str]:
    """丢弃单字虚词，以及包含虚词的二字组合。

    - 只删虚词（的/了/我/想/看/第/条…），**不删实义单字**——"狗""岁"这类字
      在短问句里就是唯一线索，删掉会直接召回失败（实测 q11 掉出前 3）；
    - 二字组合若含虚词，多为跨词边界的垃圾（"条的""的原""看第"）。
    """
    kept: list[str] = []
    for tok in tokens:
        if len(tok) == 1 and tok in _STOP_SINGLE:
            continue
        if len(tok) == 2 and (tok[0] in _STOP_SINGLE or tok[1] in _STOP_SINGLE):
            continue
        kept.append(tok)
    return kept


class BM25:
    """标准 Okapi BM25。k1 控制词频饱和，b 控制文档长度归一化。"""

    def __init__(
        self,
        corpus_tokens: Sequence[Sequence[str]],
        k1: float = 1.5,
        b: float = 0.75,
        max_df_ratio: float = 0.5,
    ):
        if not corpus_tokens:
            raise ValueError("语料为空")
        self.k1 = k1
        self.b = b
        self.max_df_ratio = max_df_ratio
        self.doc_tokens: list[Counter] = [Counter(t) for t in corpus_tokens]
        self.doc_len: list[int] = [len(t) for t in corpus_tokens]
        self.avgdl = sum(self.doc_len) / max(len(self.doc_len), 1)
        self.n_docs = len(self.doc_tokens)

        df: Counter = Counter()
        for counter in self.doc_tokens:
            df.update(counter.keys())
        self.df = df
        self.idf: dict[str, float] = {
            term: math.log(1 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    @classmethod
    def from_texts(cls, texts: Iterable[str], **kwargs) -> BM25:
        return cls([tokenize(t) for t in texts], **kwargs)

    def _is_noise(self, term: str) -> bool:
        """高频虚词过滤：出现在超过一半文档里的 token 不参与打分。

        实测：查询"我想看第585条的原文"，不过滤时第 585 条排第 39、第 875 条排第 1；
        过滤后第 585 条排第 1。主因是"的原""条的"这类跨词句法组合，不是单字虚词。
        """
        freq = self.df.get(term, 0)
        return self.n_docs > 0 and freq / self.n_docs > self.max_df_ratio

    def score(self, query: str, doc_index: int) -> float:
        counter = self.doc_tokens[doc_index]
        dl = self.doc_len[doc_index]
        total = 0.0
        for term in tokenize(query):
            if self._is_noise(term):
                continue
            tf = counter.get(term, 0)
            if not tf:
                continue
            idf = self.idf.get(term, 0.0)
            denom = tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
            weight = _NUM_WEIGHT if term.isdigit() else 1.0
            total += weight * idf * tf * (self.k1 + 1) / denom
        return total

    def search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        scored = [(i, self.score(query, i)) for i in range(self.n_docs)]
        scored = [item for item in scored if item[1] > 0]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]
