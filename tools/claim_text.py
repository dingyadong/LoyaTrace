"""只识别有明确对象的读数和比较。未命中的内容仍须逐句审查。"""
from fractions import Fraction
import re
from unicodedata import normalize

from tools.claim_evidence import issue


def multiple_sentences(text):
    # 小数、版本号、Lean 路径中的点不分句。缩写不明确时要求拆句。
    return bool(re.search(r"[。！？；!?;]\s*\S|\.(?:\s+\S|(?=[A-Z][a-z]+\s))", text))


DTYPE = re.compile(r"(?<![a-z0-9])(?:bf(?:loat)?16|f(?:loat|p)(?:16|32|64))(?![a-z0-9])", re.I)
NUMBER = r"(?:\d+(?:\.\d+)?|\.\d+)"
VALUE = rf"{NUMBER}(?:\s*(?:%|/\s*\d+))?"
CONNECT = r"(?:→|->|变(?:为|成)|改为|(?:提[高升]|降[低]?|增加|减少|升|增|下降|上升)(?:了)?(?:到|至|为)|到|至|\bto\b)"
BEFORE = r"(?:干预前|原始|基线|before|baseline)"
AFTER = r"(?:干预后|指定份额后|指定后|after|promote)"
ARM = rf"(?:{BEFORE}|{AFTER}|清零后|erase)"
SCORE = r"(?:答对(?:了|数)?|正确(?:数|率)?|准确率|答对率|accuracy|correct(?: answers?)?)"
EQ = r"\s*(?:是|为|有|计|了|[=:]|was|is|of)?\s*"
DIRECTIONS = {"增加": r"提高|提升|增加|上升|升高|增长|increased?|rose|improved?",
              "减少": r"下降|降低|减少|下滑|decreased?|fell|dropped?",
              "不变": r"不变|持平|没有变化|未变|unchanged|stayed the same"}


def inspect_quote(text, values, conditions):
    """values 为从逐题记录独立复算的各精度观测量，不读取提交者的报数。"""
    text = normalize("NFKC", text)
    checked, problems = [], []

    def compare(field, reported, expected, ok):
        item = dict(field=field, reported=str(reported), expected=str(expected), match=ok)
        if item in checked:
            return
        checked.append(item)
        if not ok:
            problems.append(issue(f"原句 {field} 报 {reported}，复算 {expected}"))

    for hit in re.finditer(r"(?:模型(?:名称)?(?:为|是|[:=])|model\s*[:=])\s*([\w.-]+[a-z0-9_])", text, re.I):
        name = conditions["model"]["name"]
        compare("模型名称", hit[1], name, hit[1].casefold() == name.casefold())
    for hit in re.finditer(r"(?<![a-z])(?:cuda|gpu|cpu)(?![a-z])", text, re.I):
        wanted = "cpu" if hit[0].lower() == "cpu" else "cuda"
        compare("设备", hit[0], conditions["device"], wanted == conditions["device"])
    if re.search(r"(?:所有|任意|全部)(?:的)?(?:模型|数据(?:集)?|设备|显卡)|(?:all|any) (?:models|datasets|devices)\b", text, re.I):
        problems.append(issue("原句涉及未测范围，不能从本轮记录推广"))

    markers = list(DTYPE.finditer(text))
    names = [m[0].lower().replace("bfloat", "bf").replace("float", "fp") for m in markers]
    for d in dict.fromkeys(names):
        compare("精度", d, ", ".join(values), d in values)
    for n in re.findall(r"(?:共|本次|共计|总计|这|一共)\s*(\d+)\s*(?:道?题|条|个样本)|(\d+)\s*(?:samples|questions|examples)\b", text, re.I):
        total = next(iter(values.values()))["baseline.total"]
        count = int(n[0] or n[1])
        compare("样本数", count, total, count == total)

    def section(fragment, dtype):
        row = values[dtype]

        def reading(arm, token, rate=False):
            token = "".join(token.split())
            total = row[arm + ".total"]
            if "/" in token:
                token, denominator = token.split("/")
                compare(dtype + " 样本数", denominator, total, int(denominator) == total)
                rate = False  # 3/6 的分子是答对数。
            if token.endswith("%") or rate:
                ratio = Fraction(row[arm + ".correct"], total)
                percent = token.endswith("%")
                actual = ratio * 100 if percent else ratio
                expected = f"{float(actual):.12g}" + ("%" if percent else "")
                compare(dtype + " " + arm + ".accuracy", token, expected, Fraction(token.rstrip("%")) == actual)
            else:
                actual = row[arm + ".correct"]
                compare(dtype + " " + arm + ".correct", token, actual, Fraction(token) == actual)

        for hit in re.finditer(rf"({ARM})\s*[,、:]?\s*(?:的)?\s*({SCORE})?{EQ}({VALUE})", fragment, re.I):
            arm = ("baseline" if re.fullmatch(BEFORE, hit[1], re.I) else
                   "promote" if re.fullmatch(AFTER, hit[1], re.I) else "erase")
            rate = bool(re.search("率|accuracy", hit[2] or "", re.I))
            reading(arm, hit[3], rate)
        for hit in re.finditer(rf"(?<![a-zA-Z0-9.])({VALUE})\s*(?:道?题|道)?\s*{CONNECT}\s*({VALUE})", fragment, re.I):
            prefix = fragment[:hit.start()]
            rate = bool(re.search(r"(?:率|accuracy)[^,。]{0,16}$", prefix, re.I))
            reading("baseline", hit[1], rate)
            reading("promote", hit[2], rate)
        for key, value in re.findall(rf"((?:baseline|promote|erase)\.(?:correct|total|accuracy)|bounds\.\w+|(?:余弦|注意力)?份额[上下]界){EQ}({VALUE})", fragment):
            key = {"上界": "bounds.max_ceiling", "下界": "bounds.min_lower"}.get(key[-2:], key)
            if key not in row:
                problems.append(issue(f"原句 {dtype} 没有可核对的 {key}"))
            elif key.endswith((".accuracy", ".correct")):
                reading(key.split(".")[0], value, key.endswith(".accuracy"))
            else:
                amount, _, denominator = "".join(value.rstrip("%").split()).partition("/")
                factor = int(denominator) if denominator else 100 if value.endswith("%") else 1
                compare(dtype + " " + key, value, row[key],
                        factor > 0 and Fraction(amount) == Fraction(str(row[key])) * factor)
        if re.search(SCORE, fragment, re.I) and not re.search(r"(?:没有|未|不|not )\s*(?:增|减|提|降|升|increase|decrease)", fragment):
            a, b = row["baseline.correct"], row["promote.correct"]
            actual = "增加" if b > a else "减少" if b < a else "不变"
            for label, words in DIRECTIONS.items():
                if re.search(rf"{SCORE}\s*(?:从\s*\d+(?:\.\d+)?%?\s*)?(?:{words})", fragment, re.I):
                    compare(dtype + " 答对数变化", label, actual, actual == label)

    if len(markers) <= 1:
        for dtype in names or values:
            if dtype in values:
                section(DTYPE.sub(" ", text), dtype)
    else:
        for i, (m, dtype) in enumerate(zip(markers, names)):
            if dtype in values:
                end = markers[i+1].start() if i+1 < len(markers) else len(text)
                section(text[m.end():end], dtype)
    return checked, problems
