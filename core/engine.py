"""Offline rules, entity extraction, templates, and lightweight TF-IDF search."""
from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import yaml
from jinja2 import Environment, StrictUndefined

_TEMPLATE_ENV = Environment(autoescape=False, undefined=StrictUndefined, keep_trailing_newline=True)


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8-sig") as stream:
        data = yaml.safe_load(stream) or {}
    if not isinstance(data, dict):
        raise ValueError("规则配置根节点必须是映射对象。")
    data.setdefault("extractors", {})
    data.setdefault("rules", [])
    return data


def extract_entities(text: str, extractors: Mapping[str, str]) -> dict:
    result = {}
    for name, pattern in extractors.items():
        try:
            matches = re.findall(str(pattern), text or "")
        except re.error as exc:
            raise ValueError("实体提取正则无效：{} ({})".format(name, exc)) from exc
        if matches:
            first = matches[0]
            result[name] = " ".join(str(value) for value in first) if isinstance(first, tuple) else str(first)
        else:
            result[name] = ""
    return result


def _rule_matches(rule: Mapping[str, object], text: str, record: Optional[Mapping[str, object]] = None) -> bool:
    haystack = (text or "").casefold()
    keywords = rule.get("keywords", []) or []
    if isinstance(keywords, str):
        keywords = [keywords]
    if keywords and not any(str(keyword).casefold() in haystack for keyword in keywords):
        return False
    if record:
        for field, rule_key in (("所属系统", "system"), ("请求类型", "request_type")):
            expected = str(rule.get(rule_key, "")).strip()
            actual = str(record.get(field, "")).strip()
            if expected and expected != "*" and expected.casefold() not in actual.casefold():
                return False
    return bool(keywords) or bool(rule.get("system")) or bool(rule.get("request_type"))


def match_rule(rules: Sequence[Mapping[str, object]], text: str, record: Optional[Mapping[str, object]] = None) -> Optional[dict]:
    for rule in rules:
        if _rule_matches(rule, text, record):
            return dict(rule)
    return None


def render_template(template: str, context: Mapping[str, object]) -> str:
    return _TEMPLATE_ENV.from_string(template or "").render(**dict(context))


def render_rule(rule: Optional[Mapping[str, object]], context: Mapping[str, object]) -> Tuple[str, str]:
    if not rule:
        return "", ""
    return render_template(str(rule.get("sql_template", "")), context), render_template(str(rule.get("opinion_template", "")), context)


def tokenize(text: str) -> List[str]:
    """Create useful terms for Latin identifiers and Chinese text without dependencies."""
    text = (text or "").lower()
    terms = re.findall(r"[a-z0-9_]+|[一-鿿]+", text)
    tokens = []
    for term in terms:
        if re.fullmatch(r"[一-鿿]+", term):
            tokens.extend(term[i:i + 2] for i in range(max(1, len(term) - 1)))
            if len(term) == 1:
                tokens.append(term)
        else:
            tokens.append(term)
    return tokens


def build_tfidf(records: Iterable[Mapping[str, object]]) -> dict:
    docs = []
    for record in records:
        text = "{} {}".format(record.get("标题", ""), record.get("详述", ""))
        docs.append({"ticket": str(record.get("运维号", "")), "title": str(record.get("标题", "")),
                     "description": str(record.get("详述", "")), "opinion": str(record.get("日志意见", "")),
                     "terms": Counter(tokenize(text))})
    document_frequency = Counter()
    for doc in docs:
        document_frequency.update(doc["terms"].keys())
    total = len(docs)
    idf = {term: math.log((1 + total) / (1 + frequency)) + 1.0 for term, frequency in document_frequency.items()}
    indexed = []
    for doc in docs:
        weighted = {term: (1 + math.log(count)) * idf[term] for term, count in doc["terms"].items()}
        norm = math.sqrt(sum(value * value for value in weighted.values())) or 1.0
        indexed.append({"ticket": doc["ticket"], "title": doc["title"], "description": doc["description"],
                        "opinion": doc["opinion"], "vector": {term: value / norm for term, value in weighted.items()}})
    return {"version": 1, "document_count": total, "idf": idf, "documents": indexed}


def save_tfidf(index: Mapping[str, object], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(index, stream, ensure_ascii=False, indent=2)


def load_tfidf(path: str) -> dict:
    if not os.path.exists(path):
        return {"version": 1, "document_count": 0, "idf": {}, "documents": []}
    with open(path, "r", encoding="utf-8") as stream:
        data = json.load(stream)
    return data if isinstance(data, dict) else {"version": 1, "document_count": 0, "idf": {}, "documents": []}


def search_similar(query: str, index: Mapping[str, object], limit: int = 3,
                   semantic_engine=None, semantic_index: Optional[Mapping[str, object]] = None) -> List[dict]:
    """Search with TF-IDF, optionally blending in local semantic similarity."""
    idf = index.get("idf", {})
    terms = Counter(tokenize(query))
    weighted = {term: (1 + math.log(count)) * float(idf.get(term, 0.0)) for term, count in terms.items() if idf.get(term)}
    norm = math.sqrt(sum(value * value for value in weighted.values())) or 1.0
    query_vector = {term: value / norm for term, value in weighted.items()}
    tfidf_documents = index.get("documents", [])
    tfidf_scores = {}
    documents_by_ticket = {}
    for document in tfidf_documents:
        ticket = str(document.get("ticket", ""))
        documents_by_ticket[ticket] = dict(document)
        tfidf_vector = document.get("vector", {})
        tfidf_scores[ticket] = sum(value * float(tfidf_vector.get(term, 0.0)) for term, value in query_vector.items())

    semantic_scores = {}
    semantic_documents = {}
    try:
        available = semantic_engine is not None and semantic_engine.is_available()
        semantic_docs = semantic_index or {}
        semantic_tickets = semantic_docs.get("tickets", [])
        matrix = semantic_docs.get("vectors", [])
        if available and len(semantic_tickets) and len(matrix) == len(semantic_tickets):
            encoded = semantic_engine.encode([query])
            if encoded is not None and len(encoded):
                query_embedding = encoded[0]
                for position, ticket in enumerate(semantic_tickets):
                    semantic_scores[str(ticket)] = max(0.0, float((matrix[position] * query_embedding).sum()))
                    semantic_documents[str(ticket)] = {
                        "ticket": str(ticket),
                        "title": semantic_docs.get("titles", [""] * len(semantic_tickets))[position],
                        "description": semantic_docs.get("descriptions", [""] * len(semantic_tickets))[position],
                        "opinion": semantic_docs.get("opinions", [""] * len(semantic_tickets))[position],
                    }
    except Exception:
        semantic_scores = {}
        semantic_documents = {}

    use_hybrid = bool(semantic_scores)
    candidates = set(tfidf_scores)
    if use_hybrid:
        candidates.update(semantic_scores)
    results = []
    for ticket in candidates:
        tfidf_score = tfidf_scores.get(ticket, 0.0)
        semantic_score = semantic_scores.get(ticket, 0.0) if use_hybrid else 0.0
        score = 0.35 * tfidf_score + 0.65 * semantic_score if use_hybrid else tfidf_score
        if score <= 0:
            continue
        document = dict(documents_by_ticket.get(ticket) or semantic_documents.get(ticket, {"ticket": ticket}))
        document.update({"tfidf_score": tfidf_score, "semantic_score": semantic_score, "score": score})
        results.append(document)
    return sorted(results, key=lambda row: row["score"], reverse=True)[:max(0, limit)]



def _record_search_text(record: Mapping[str, object]) -> str:
    return " ".join(str(record.get(key, "")) for key in ("标题", "详述", "日志意见"))


def _usable_opinion(value: object) -> str:
    opinion = str(value or "").strip()
    if not opinion or opinion in {"转派", "已阅"}:
        return ""
    return opinion


def _generalize_opinion(opinion: str) -> str:
    """Replace concrete identifiers and dates with safe template variables."""
    text = opinion
    text = re.sub(r"(?i)(批单号[：:\s]*)[A-Z0-9][A-Z0-9_-]*", r"\1{{ endorsement_no }}", text)
    text = re.sub(r"(?<![0-9])\d{10,16}(?![0-9])", "{{ policy_no }}", text)
    text = re.sub(r"(?<!\d)(?:20\d{2}[-/.年]\d{1,2}[-/.月]\d{1,2}日?|20\d{6})(?!\d)", "{{ effective_date }}", text)
    return text


def _rule_keywords(rule: Mapping[str, object]) -> List[str]:
    values = rule.get("keywords", []) or []
    return [str(values)] if isinstance(values, str) else [str(value) for value in values]


def build_rule_recommendations(records: Iterable[Mapping[str, object]], rules: Sequence[Mapping[str, object]],
                               min_cluster_size: int = 3, keyword_limit: int = 4) -> dict:
    """Build offline rule drafts and keyword proposals from historical tickets."""
    rows = list(records)
    matched_by_rule = {str(rule.get("id", "RULE_{}".format(index + 1))): [] for index, rule in enumerate(rules)}
    unmatched = []
    for record in rows:
        text = "{} {}".format(record.get("标题", ""), record.get("详述", ""))
        matched = match_rule(rules, text, record)
        if matched:
            key = str(matched.get("id", ""))
            matched_by_rule.setdefault(key, []).append(record)
        else:
            unmatched.append(record)

    stop = {"问题", "处理", "系统", "客户", "需要", "进行", "相关", "功能", "数据", "业务", "工单", "申请", "请问", "希望"}
    proposals = []
    clusters = {}
    for record in unmatched:
        system = str(record.get("所属系统", "")).strip() or "未指定系统"
        request_type = str(record.get("请求类型", "")).strip() or "未指定请求类型"
        clusters.setdefault((system, request_type), []).append(record)
    for (system, request_type), cluster in clusters.items():
        if len(cluster) < min_cluster_size:
            continue
        counts = Counter(term for row in cluster for term in tokenize("{} {}".format(row.get("标题", ""), row.get("详述", "")))
                         if len(term) >= 2 and term not in stop)
        keywords = [term for term, _count in counts.most_common(5)]
        opinions = [_usable_opinion(row.get("日志意见")) for row in cluster]
        opinions = [opinion for opinion in opinions if opinion]
        if not opinions:
            continue
        opinion_counts = Counter(opinions)
        representative = sorted(opinion_counts, key=lambda opinion: (opinion_counts[opinion], len(opinion)), reverse=True)[0]
        generalized = _generalize_opinion(representative)
        fields = set()
        for row in cluster:
            fields.update(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*)\b", _record_search_text(row)))
        sql_lines = ["-- 自动建议：请先核实表名、字段、关联条件及访问权限。"]
        for field in sorted(fields)[:5]:
            table, column = field.split(".", 1)
            sql_lines.append("SELECT {} FROM {} WHERE {} = '{{{{ policy_no }}}}';".format("*", table, column))
        sql = "\n".join(sql_lines) if fields else "-- 请根据已核实的业务条件补充只读排查 SQL。"
        draft = {"id": "RULE_DRAFT_{:03d}".format(len(proposals) + 1),
                 "name": "{} / {} 历史工单规则草稿".format(system, request_type),
                 "system": system, "request_type": request_type,
                 "keywords": keywords or [request_type], "sql_template": sql,
                 "opinion_template": generalized}
        proposals.append({"kind": "new_rule", "title": "新增规则草稿：{} / {}".format(system, request_type),
                          "detail": "{} 单；关键词：{}；代表意见自动泛化".format(len(cluster), "、".join(draft["keywords"])),
                          "payload": draft, "count": len(cluster)})

    keyword_proposals = []
    for rule in rules:
        rule_id = str(rule.get("id", ""))
        hit_rows = matched_by_rule.get(rule_id, [])
        if not hit_rows:
            continue
        existing = [keyword.casefold() for keyword in _rule_keywords(rule)]
        counts = Counter(term for row in hit_rows for term in tokenize("{} {}".format(row.get("标题", ""), row.get("详述", "")))
                         if len(term) >= 2 and term not in stop and not any(term in keyword or keyword in term for keyword in existing))
        for term, count in counts.most_common(keyword_limit):
            if count < 2:
                continue
            keyword_proposals.append({"kind": "keyword", "title": "关键词扩充：{} + {}".format(rule_id, term),
                                      "detail": "规则历史命中 {} 单；该词出现 {} 次".format(len(hit_rows), count),
                                      "payload": {"rule_id": rule_id, "keyword": term}, "count": count})

    stats = [{"kind": "stat", "title": "历史命中统计：{}".format(rule.get("id", "")),
              "detail": "{} — {} 单".format(rule.get("name", ""), len(matched_by_rule.get(str(rule.get("id", "")), []))),
              "payload": None, "count": len(matched_by_rule.get(str(rule.get("id", "")), []))} for rule in rules]
    return {"recommendations": proposals + keyword_proposals, "rule_stats": stats,
            "unmatched_count": len(unmatched), "matched_count": sum(len(values) for values in matched_by_rule.values())}
