"""按对象检查实验原句。消去有依据的片段，保留剩余读数供报告逐段提示。"""
from fractions import Fraction
import re
from unicodedata import normalize

from tools.claim_evidence import issue


def multiple_sentences(text):
    # 小数、版本号、Lean 路径中的点不分句。缩写不明确时要求拆句。
    return bool(re.search(r"[。！？；!?;]\s*\S|\.(?:\s+\S|(?=[A-Z][a-z]+\s))", text))


NUMBER = r"(?:\d+(?:\.\d+)?|\.\d+)"
VALUE = rf"(?:{NUMBER}(?:\s*(?:%|/\s*\d+))?|零)(?!\d|\.\d|[eE][+-]?\d)"
EQ = r"\s*(?:是|为|有|计|了|[=:]|was|is|of|were)?\s*"
NEG = (r"(?:尚未|没有|未曾?|并非|而非|不是|不曾?|没)\s*(?:在|用|使用|采用|用到|进行|干预|测试|测过?|覆盖|含|包括|启用|运行|涉及|支持)?"
       r"|\b(?:without|no|(?:(?:did|does|was|were|is|has)\s+)?not)\s*"
       r"(?:(?:using|used?|test(?:ed)?|run|running|measured|cover(?:ed)?)\s+)?(?:(?:on|in|with|a|the)\s+)*")
NEG_AFTER = r"(?:(?:上\s*)?(?:尚未|未|没有)(?:测试|使用|覆盖|运行)|(?:was |were |is )?not (?:tested|used|covered))"
DTYPE = r"bf(?:loat)?16|f(?:loat|p)(?:16|32|64)"
DEVICE = r"cuda|gpu|cpu"
ALL = (r"(?:所有|任意|任何|全部)(?:的)?(?:模型|数据(?:集)?|设备|显卡|精度|参数|种子|输入|分布|训练预算)|"
       r"\b(?:all|any) (?:models|datasets|devices|inputs|seeds|parameters|distributions|precisions)\b")
LIMIT = (r"(?:(?:无法|不能|不可|不应|不|未|没有)(?:直接)?(?:推广|扩展|适用|覆盖|代表|测试)(?:到|于|至)?|"
         r"(?:(?:cannot|can't|does not|do not|not)\s+(?:(?:generalize|apply|extend|cover|test)\s+(?:to\s+)?)?))")
SCOPE = rf"({LIMIT})?\s*(?:{ALL}|普遍适用|必然|总能|完全等价|严格等价|已经证明等价|\balways\b|provably equivalent)"


def overreach(text):
    return any(not hit[1] for hit in re.finditer(SCOPE, normalize("NFKC", text), re.I))


BEFORE = r"(?:干预前|原始|基线|before|baseline)"
AFTER = r"(?:干预后|指定份额后|指定后|after|promote)"
ARM = rf"(?:{BEFORE}|{AFTER}|清零后|erase)"
SCORE = r"(?:答对率|答对(?:了|数)?|正确(?:数|率)?|准确率|\baccuracy\b|\bcorrect(?: answers?)?\b)"
UNIT = r"(?:道题?|题|个样本|条样本|条|questions?|samples?|examples?)"
CONNECT = r"(?:→|->|变(?:为|成)|改为|调(?:整)?(?:到|至)|(?:提[高升]|降低?|增加|减少|升|增|下降|上升)(?:了)?(?:到|至|为)|到|至|\bto\b)"
DIRECTIONS = {"增加": r"提高|提升|增加|上升|升高|增长|increased?|rose|improved?",
              "减少": r"下降|降低|减少|下滑|decreased?|fell|dropped?",
              "不变": r"保持不变|不变|持平|没有变化|未变|unchanged|stayed the same|remained unchanged"}
TREND = "|".join(DIRECTIONS.values())


def amount(token):
    """按原句的十进制或分数精确比较，绝不把分母当作答对数。"""
    token = "".join(token.split()).replace("零", "0")
    if "/" in token:
        a, b = token.split("/")
        return Fraction(a) / int(b) if int(b) else None
    return Fraction(token.rstrip("%")) / (100 if token.endswith("%") else 1)


CN_DIGITS = "零一二三四五六七八九"
CN_NUMBER = re.compile(r"[零〇一二两三四五六七八九十百千万亿]+")


def counts_in_digits(text):
    """仅识别计数上下文，保留“清零后”等组名。含糊的“一百二”交人工核对。"""
    def convert(match):
        left, right = text[:match.start()].rstrip(), text[match.end():].lstrip()
        if left.endswith("清") or not (re.match(rf"{UNIT}|层|个头|种精度|{CONNECT}", right, re.I) or
                                      re.search(rf"(?:{SCORE}|{CONNECT}|从|由|分别|{ARM})\s*$", left, re.I)):
            return match[0]
        raw = match[0].replace("两", "二").replace("〇", "零")
        if len(raw) == 1 and raw in CN_DIGITS:
            return str(CN_DIGITS.index(raw))
        parts = re.fullmatch(r"([一二三四五六七八九])?十([一二三四五六七八九])?", raw)
        if parts:
            return str(CN_DIGITS.index(parts[1] or "一") * 10 + CN_DIGITS.index(parts[2] or "零"))
        return match[0]

    return CN_NUMBER.sub(convert, text)


class Quote:
    def __init__(self, text):
        self.rest = counts_in_digits(normalize("NFKC", text))
        self.checked = []
        self.issues = []

    def take(self, pattern):
        # 位置保持不变。已处理的层号、份额等不会再被别的规则当作答对数。
        for hit in re.finditer(pattern, self.rest, re.I):
            self.rest = self.rest[:hit.start()] + " " * len(hit[0]) + self.rest[hit.end():]
            yield hit

    def compare(self, field, reported, expected, ok, *, metric=None):
        item = dict(field=field, reported=str(reported), expected=str(expected), match=ok)
        if metric:
            item["metric"] = metric
        if item in self.checked:
            return
        self.checked.append(item)
        if not ok:
            self.issues.append(issue(f"原句 {field} 报 {reported}，复算 {expected}"))

    def pending(self, token, reason, *, manual=False):
        field = "文字推论" if manual else "尚未核对"
        self.checked.append(dict(field=field, reported=token.strip(), expected=reason, match=None, manual=manual))
        if not manual:
            self.issues.append(issue(f"尚未核对「{token.strip()}」，{reason}", 2))

    def conditions(self, values, conditions):
        for hit in self.take(r"(?:模型(?:名称)?(?:为|是|[:=])|model\s*[:=])\s*([\w.-]+[a-z0-9_])"):
            name = conditions["model"]["name"]
            self.compare("模型名称", hit[1], name, hit[1].casefold() == name.casefold())
        for hit in self.take(rf"(?:该)?结论\s*({LIMIT})\s*(?:{ALL})"):
            self.compare("适用范围", hit[0].strip(), "仅限本轮，不能推广到未测范围", True)
        for hit in self.take(SCOPE):
            self.compare("适用范围", hit[0].strip(), "仅限本轮，不能推广到未测范围", bool(hit[1]))

        for hit in self.take(r"(\d+)\s*种精度(?:下)?"):
            self.compare("精度数", hit[1], len(values), int(hit[1]) == len(values))
        markers = []
        pattern = (rf"({NEG})?\s*(?<![a-z0-9])({DEVICE}|{DTYPE})(?![a-z0-9])"
                   rf"(?:\s*({NEG_AFTER}))?")
        previous_end = 0
        previous_negative = False
        for hit in self.take(pattern):
            joined = re.fullmatch(r"\s*(?:、|或|和|及|or|and)\s*", self.rest[previous_end:hit.start()], re.I)
            inherited = previous_negative and joined and not hit[1]
            negative = bool(hit[1] or hit[3] or inherited)
            previous_end, previous_negative = hit.end(), negative
            reported = ("未测试 " if inherited else "") + hit[0].strip()
            token = hit[2].lower()
            prefix = self.rest[:hit.start()].rstrip()
            if (re.search(r"(?:相比|对比|比较|compared (?:with|to)|versus|vs\.?)$", prefix, re.I)
                    or re.match(r"\s*(?:相比|对比|比较)", self.rest[hit.end():])):
                self.pending(hit[0], "比较对象需要独立的对照记录")
                continue
            if re.fullmatch(DEVICE, token):
                if "device" not in conditions:
                    self.pending(hit[0], "没有设备记录")
                    continue
                actual = conditions["device"]
                used = ("cpu" if token == "cpu" else "cuda") == actual
                self.compare("设备", reported, actual, used != negative)
            else:
                dtype = token.replace("bfloat", "bf").replace("float", "fp")
                if "device" not in conditions:
                    self.pending(hit[0], "没有精度记录")
                    continue
                self.compare("精度", reported, ", ".join(values), (dtype in values) != negative)
                if not negative:
                    markers.append((hit.start(2), dtype))
        return markers

    def location(self, site):
        # 实验位置一律从 0 编号，无法从模块名取得层号时不得猜测。
        layer = re.search(r"(?:^|\.)(\d+)$", site.get("layer", ""))
        for hit in self.take(r"(?:第\s*(\d+)\s*(?:到|至|[-–~])\s*第?\s*(\d+)\s*层|"
                             r"layers?\s*(\d+)\s*(?:to|[-–~])\s*(\d+))"):
            start, end = (int(x) for x in hit.groups() if x is not None)
            if layer:
                self.compare("干预层", hit[0], site["layer"], start == end == int(layer[1]))
            else:
                self.pending(hit[0], "本轮记录只有模块名，无法确定层号")
        patterns = (
            ("layer", "干预层", r"(?:第\s*(\d+)\s*层|(?:层号|(?:model\.)?layers?\.?)\s*[=:]?\s*(\d+))"),
            ("head", "注意力头", r"(?:第\s*(\d+)\s*个?\s*(?:注意力)?头|(?:注意力头|头号|头|head)\s*[=:]?\s*(\d+))"),
            ("target", "目标键", r"(?:第\s*(\d+)\s*个?目标键|(?:(?:目标)?键(?:位置)?|target(?: key)?|key)\s*[=:为是]?\s*(\d+))"),
            ("query", "查询位置", r"(?:查询(?:位置)?|query(?: position)?)\s*[=:]?\s*(-?\d+)"),
        )
        for key, label, pattern in patterns:
            for hit in self.take(rf"({NEG})?\s*(?:{pattern})"):
                reported = int(next(x for x in hit.groups()[1:] if x is not None))
                if key not in site or (key == "layer" and not layer):
                    self.pending(hit[0], f"无法确定{label}")
                else:
                    actual = int(layer[1]) if key == "layer" else site[key]
                    self.compare(label, hit[0].strip(), site[key], (reported == actual) != bool(hit[1]))

    def shares(self, site, groups):
        subject = r"(?:目标键|注意力|目标|target(?: key)?\s*|attention\s*)?(?:份额|权重|share|weight)"
        change = rf"(?:从|由|from)\s*({VALUE})\s*{CONNECT}"
        assign = r"(?:指定为|强制设为|设置为|设为|调至|调整为|设成|提高到|降低到|指定到|=|:|was set to|set to|to)"
        for hit in self.take(rf"(?:{subject}\s*(?:{change}|{assign})|指定\s*{subject}{EQ})\s*({VALUE})"):
            if hit[1]:
                for dtype, row in groups.items():
                    if "bounds.min_weight" not in row:
                        self.pending(hit[1], "没有份额记录")
                        continue
                    lo, hi = row["bounds.min_weight"], row["bounds.max_weight"]
                    v = amount(hit[1])
                    if lo != hi and v is not None and Fraction(str(lo)) <= v <= Fraction(str(hi)):
                        self.pending(hit[1], "原始份额因样本而异，请说明样本或统计量")
                    else:
                        self.compare(dtype + " 原始份额", hit[1], f"{lo} 至 {hi}", Fraction(str(lo)) == v == Fraction(str(hi)))
            if "required" in site:
                self.compare("指定份额", hit[2], site["required"], amount(hit[2]) == Fraction(str(site["required"])))
            else:
                self.pending(hit[2], "存档中缺少指定份额")

    def reading(self, groups, arm, token, rate=False):
        token = "".join(token.split()).replace("零", "0")
        for dtype, row in groups.items():
            if arm + ".total" not in row:
                self.pending(token, "没有对应实验组 " + arm)
                continue
            total = row[arm + ".total"]
            value, _, denominator = token.partition("/")
            if denominator:
                self.compare(dtype + " 样本数", denominator, total, int(denominator) == total)
            actual = row[arm + ".correct"]
            if (rate and not denominator) or token.endswith("%"):
                ratio = Fraction(actual, total)
                display = f"{float(ratio * 100):.12g}%" if token.endswith("%") else str(ratio)
                self.compare(dtype + " " + arm + ".accuracy", token, display, amount(token) == ratio,
                             metric=arm + ".accuracy")
            else:
                self.compare(dtype + " " + arm + ".correct", value, actual, amount(value) == actual,
                             metric=arm + ".correct")

    def direction(self, groups, word, negative=False):
        label = next(k for k, words in DIRECTIONS.items() if re.fullmatch(words, word, re.I))
        for dtype, row in groups.items():
            a, b = row["baseline.correct"], row["promote.correct"]
            actual = "增加" if b > a else "减少" if b < a else "不变"
            self.compare(dtype + " 答对数变化", ("未" if negative else "") + label, actual, (label == actual) != negative,
                         metric="direction")

    def scores(self, groups):
        def is_rate(score):
            return bool(re.search("率|accuracy", score or "", re.I))

        def arm(label):
            return ("baseline" if re.fullmatch(BEFORE, label, re.I) else
                    "promote" if re.fullmatch(AFTER, label, re.I) else "erase")

        def pair(a, b, score=None):
            self.reading(groups, "baseline", a, is_rate(score))
            self.reading(groups, "promote", b, is_rate(score))

        # 显式字段使用其原有单位，不把理论上界或份额误作正确数。
        keys = r"(?:baseline|promote|erase)\.(?:correct|total|accuracy|flips|max_abs_delta|mean_abs_delta)|bounds\.\w+|(?:余弦|注意力)?份额[上下]界"
        for hit in self.take(rf"({keys}){EQ}({VALUE})"):
            key, value = hit[1], hit[2]
            key = {"上界": "bounds.max_ceiling", "下界": "bounds.min_lower"}.get(key[-2:], key.lower())
            if key.endswith((".accuracy", ".correct")) and not key.startswith("bounds."):
                self.reading(groups, key.split(".")[0], value, key.endswith(".accuracy"))
            else:
                for dtype, row in groups.items():
                    if key not in row:
                        self.issues.append(issue(f"原句 {dtype} 没有可核对的 {key}"))
                    else:
                        self.compare(dtype + " " + key, value, row[key], amount(value) == Fraction(str(row[key])),
                                     metric=key)

        # 先取分母，再读各个实验组。没有“答对”或明确组别的数字不当作分子。
        def total(token):
            expected = next(iter(groups.values()))["baseline.total"]
            self.compare("样本数", token, expected, int(token) == expected, metric="baseline.total")

        for hit in self.take(rf"({ARM})\s*没有\s*1\s*道题?\s*答(对|错)"):
            count = 0 if hit[2] == "对" else next(iter(groups.values()))["baseline.total"]
            self.reading(groups, arm(hit[1]), str(count))
        for hit in self.take(rf"({ARM})\s*[,、:]?\s*(?:共|总计)?\s*(?:(\d+)\s*{UNIT}|(?:所有|全部)题目?)\s*"
                             r"(?:都|均|全)\s*答(对|错)了?"):
            if hit[2]:
                total(hit[2])
            count = next(iter(groups.values()))["baseline.total"] if hit[3] == "对" else 0
            self.reading(groups, arm(hit[1]), str(count))
        for hit in self.take(rf"({ARM})\s*[,、:]?\s*(?:共|总计)?\s*(\d+)\s*{UNIT}\s*"
                             rf"(?:中|里|当中|,?\s*其中)\s*({SCORE}){EQ}({VALUE})"):
            total(hit[2])
            self.reading(groups, arm(hit[1]), hit[4], is_rate(hit[3]))
        for hit in self.take(rf"({ARM})\s*({SCORE})?\s*(\d+)\s*{UNIT}\s*中(?:的|有)?\s*({VALUE})\s*{UNIT}?\s*({SCORE})?"):
            total(hit[3])
            if hit[2] or hit[5]:
                self.reading(groups, arm(hit[1]), hit[4], is_rate(hit[2] or hit[5]))
            else:
                self.pending(hit[0], "请标明分子对应的指标")
        for hit in self.take(rf"({ARM})\s*(?:(?:the\s+)?intervention)?\s*[:,]?\s*(\d+)\s+(?:out of|of)\s+"
                             r"(\d+)(?:\s+questions)?\s+(?:were\s+)?correct\b"):
            total(hit[3])
            self.reading(groups, arm(hit[1]), hit[2])
        for hit in self.take(rf"(?:共计|共测试|共|本次|总计|这|一共|跑了)\s*(\d+)\s*{UNIT}|"
                             r"(?<![\d./])(\d+)\s*(?:samples|questions|examples)\b"):
            total(hit[1] or hit[2])

        both = r"(?:干预前后|干预前(?:和|与)干预后|基线(?:和|与)干预后|before and after)"
        for hit in self.take(rf"({VALUE})\s+and\s+({VALUE})\s+(correct(?: answers?)?)\s+before and after"):
            pair(hit[1], hit[2], hit[3])
        for hit in self.take(rf"(?:{both}\s*)?(?:分别|依次)\s*({SCORE}){EQ}({VALUE})\s*{UNIT}?\s*(?:和|与|及|、|,)\s*({VALUE})"):
            pair(hit[2], hit[3], hit[1])
        for hit in self.take(rf"(?:{both}\s*(?:干预)?\s*)?({SCORE})\s*(?:分别|依次|before and after)?{EQ}"
                             rf"({VALUE})\s*{UNIT}?\s*(?:和|与|及|、|and)\s*({VALUE})\s*(?:,?\s*respectively)?"):
            pair(hit[2], hit[3], hit[1])
        for hit in self.take(rf"{both}\s*(?:答对数)?\s*(?:均|都|各)\s*({SCORE})?{EQ}({VALUE})"):
            pair(hit[2], hit[2], hit[1])

        for hit in self.take(rf"({SCORE}){EQ}({VALUE})\s+before and after\b"):
            pair(hit[2], hit[2], hit[1])
        for hit in self.take(rf"({SCORE})\s*(?:都|均)?\s*(?:({TREND})|changed?|went|变化)?\s*(?:从|由|为|from)?\s*"
                             rf"({VALUE})\s*{UNIT}?\s*({CONNECT})\s*({VALUE})"):
            pair(hit[3], hit[5], hit[1])
            trend = hit[2] or re.sub(r"(?:了)?(?:到|至|为)$", "", hit[4])
            if re.fullmatch(TREND, trend, re.I):
                self.direction(groups, trend)
        for hit in self.take(rf"({ARM})\s*(?:结果)?\s*[:,、]?\s*,?\s*(?:的)?\s*({SCORE})?(?:也)?{EQ}({VALUE})"):
            self.reading(groups, arm(hit[1]), hit[3], is_rate(hit[2]))
        for hit in self.take(rf"({VALUE})\s*(?:correct(?: answers?)?)\s+({ARM})\b"):
            self.reading(groups, arm(hit[2]), hit[1])
        for hit in self.take(rf"答对数\s*(增加|减少|上升|下降|提高|降低)了?\s*(\d+)\s*{UNIT}"):
            delta = int(hit[2]) * (1 if hit[1] in ("增加", "上升", "提高") else -1)
            for dtype, row in groups.items():
                actual = row["promote.correct"] - row["baseline.correct"]
                self.compare(dtype + " 答对数变化量", delta, actual, delta == actual, metric="direction")
        for hit in self.take(rf"{SCORE}\s*(?:均|都)?\s*(未|没有|不|did not|not)?\s*({TREND})了?"):
            self.direction(groups, hit[2], bool(hit[1]))

        # 快捷写法只在独立读数中生效。带别的变量名的范围绝不套用答对数。
        for hit in self.take(rf"(?:^|,)\s*:?\s*(?:从|由|from)?\s*({VALUE})\s*{UNIT}?\s*{CONNECT}\s*"
                             rf"({VALUE})\s*{UNIT}?\s*(?=[,。.]|$)"):
            pair(hit[1], hit[2])

    def residual(self):
        for part in re.split(r"[,。;!?]", self.rest):
            part = part.strip(" :.")
            if not part:
                continue
            if re.search(r"\d|[零〇一二两三四五六七八九十百千万亿]+\s*(?:道|题|层|个头|条|%)|答[对错](?:了|数)?[零〇一二两三四五六七八九十百千万亿]", part):
                self.pending(part, "无法确定读数对应的指标或组别，请标明对象和单位")
            elif re.fullmatch(r"(?:(?:本轮|本次|样本|的|在|使用|干预位于|指定份额前后|指定份额后|答对数在|"
                              r"采用|精度|上|中|后|将|把|干预|以|和|而|其中|个|道|题|仅|为|"
                              r"on|the|a|in|with|using|and|respectively|after intervention|\s)+)", part, re.I):
                continue
            else:
                self.pending(part, "文字含义须由独立审查者逐句核对", manual=True)


def inspect_quote(text, values, conditions):
    """只依据存档条件与逐题复算值。match 为 None 时必须区分未核对读数和待人审文字。"""
    quote = Quote(text)
    markers = quote.conditions(values, conditions)
    site = conditions.get("site", {})
    quote.location(site)
    # 否定精度不切分实验组。没有限定精度的读数要求各组都相符。
    original = quote.rest
    spans = []
    for start, dtype in markers:
        if spans and re.fullmatch(r"(?:[\s,、/&]|和|与|及|and)*", original[spans[-1][0]:start], re.I):
            group = spans[-1][1]
        else:
            group = {}
            spans.append((start, group))
        if dtype in values:
            group[dtype] = values[dtype]
    if len(spans) == 1:
        spans[0] = (0, spans[0][1])
    else:
        spans.insert(0, (0, values))
    spans.append((len(original), {}))
    for (start, groups), (end, _) in zip(spans, spans[1:]):
        quote.rest = original[start:end]
        if groups:
            quote.shares(site, groups)
            quote.scores(groups)
        quote.residual()
    return quote.checked, quote.issues
