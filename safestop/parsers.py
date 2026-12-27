# -*- coding: utf-8 -*-
"""可插拔答案解析器：支持 Strict / Clean 数学数值解析、平衡括号 \\boxed{} 与多选题选项解析。"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from typing import Optional, Set


def canonical_decimal(num_str: str) -> Optional[str]:
    """将数字字符串规范化为去逗号、去末尾零的标准十进制字符串。"""
    s = num_str.strip().replace(",", "").replace("$", "").strip()
    if s.endswith("."):
        s = s[:-1]
    if not s or not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)", s):
        return None
    try:
        d = Decimal(s).normalize()
    except InvalidOperation:
        return None
    if d == 0:
        return "0"
    txt = format(d, "f")
    if "." in txt:
        txt = txt.rstrip("0").rstrip(".")
    return txt


def parse_strict_numeric(raw_trial: str) -> Optional[str]:
    """Strict 数值解析器：仅接受首行裸数字或单个 \\boxed{num}。"""
    if not raw_trial:
        return None
    lines = raw_trial.splitlines()
    first_line = lines[0].strip() if lines else ""
    if not first_line:
        return None
    s = first_line.rstrip(".").strip()
    m = re.fullmatch(r"\\boxed\{\s*\$?\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*\$?\s*\}", s)
    if m:
        return canonical_decimal(m.group(1))
    m2 = re.fullmatch(r"\$?\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)", s)
    if m2:
        return canonical_decimal(m2.group(1))
    return None


def parse_clean_numeric(raw_trial: str) -> Optional[str]:
    """Clean 数值解析器：去除货币符号，支持 \\boxed{num}、首行等式右值及常见答案句式。"""
    if not raw_trial or not raw_trial.strip():
        return None
    m_box = re.search(r"\\boxed\{\s*\$?\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*\$?\s*\}", raw_trial)
    if m_box:
        return canonical_decimal(m_box.group(1))
    lines = [ln.strip() for ln in raw_trial.splitlines() if ln.strip()]
    if not lines:
        return None
    s_clean = re.sub(r"^\$+|\$+$", "", lines[0].rstrip(".")).strip()
    m_num = re.fullmatch(r"\$?\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)", s_clean)
    if m_num:
        return canonical_decimal(m_num.group(1))
    if "=" in s_clean:
        rhs = re.sub(r"^\$+|\$+$", "", s_clean.split("=")[-1].strip().rstrip(".")).strip()
        m_rhs = re.match(r"^\$?\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?:\s*(?:\.|,|$))", rhs)
        if m_rhs:
            return canonical_decimal(m_rhs.group(1))
    m_ans = re.search(r"(?:answer\s*(?:is|:)\s*\$?\s*)([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)", s_clean, re.I)
    if m_ans:
        return canonical_decimal(m_ans.group(1))
    return None


def extract_boxed(raw_trial: str) -> Optional[str]:
    """平衡花括号提取最后一个 \\boxed{...} 内容（适用于竞赛数学符号答案）。"""
    if not raw_trial:
        return None
    idx = raw_trial.rfind(r"\boxed{")
    if idx == -1:
        return None
    start = idx + len(r"\boxed{")
    depth = 1
    i = start
    while i < len(raw_trial) and depth > 0:
        if raw_trial[i] == "{":
            depth += 1
        elif raw_trial[i] == "}":
            depth -= 1
        i += 1
    if depth != 0:
        return None
    return raw_trial[start : i - 1].strip()


def parse_multiple_choice(raw_trial: str, valid_letters: Set[str] = frozenset({"A", "B", "C", "D", "E"})) -> Optional[str]:
    """多选题字母解析器（自动将数字 1~5 映射为 A~E）。"""
    if not raw_trial or not raw_trial.strip():
        return None
    digit_map = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E"}
    valid = {digit_map.get(v.upper(), v.upper()) for v in valid_letters}
    m_box = re.search(r"\\boxed\{\s*\(?([A-Ea-e1-5])\)?\.?\s*\}", raw_trial)
    if m_box:
        cand = digit_map.get(m_box.group(1).upper(), m_box.group(1).upper())
        if cand in valid:
            return cand
    first_line = next((ln.strip() for ln in raw_trial.splitlines() if ln.strip()), "")
    s = re.sub(r"[\*\$`]", "", first_line).strip()
    m_head = re.match(r"^\(?([A-Ea-e1-5])\)?(?:\s*[\.\:\)\-]|$|\s+)", s)
    if m_head:
        cand = digit_map.get(m_head.group(1).upper(), m_head.group(1).upper())
        if cand in valid:
            return cand
    m_ans = re.search(r"(?:answer|option|choice)\s*(?:is|:)?\s*\(?([A-Ea-e1-5])\)?\b", s, re.I)
    if m_ans:
        cand = digit_map.get(m_ans.group(1).upper(), m_ans.group(1).upper())
        if cand in valid:
            return cand
    return None
