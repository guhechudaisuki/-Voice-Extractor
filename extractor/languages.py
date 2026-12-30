"""Whisper language codes and Studio labels, without inference dependencies."""
from __future__ import annotations

import re


_NAMES = {
    "af": "南非荷兰语", "am": "阿姆哈拉语", "ar": "阿拉伯语", "as": "阿萨姆语",
    "az": "阿塞拜疆语", "ba": "巴什基尔语", "be": "白俄罗斯语", "bg": "保加利亚语",
    "bn": "孟加拉语", "bo": "藏语", "br": "布列塔尼语", "bs": "波斯尼亚语",
    "ca": "加泰罗尼亚语", "cs": "捷克语", "cy": "威尔士语", "da": "丹麦语",
    "de": "德语", "el": "希腊语", "en": "英语", "es": "西班牙语", "et": "爱沙尼亚语",
    "eu": "巴斯克语", "fa": "波斯语", "fi": "芬兰语", "fo": "法罗语", "fr": "法语",
    "gl": "加利西亚语", "gu": "古吉拉特语", "ha": "豪萨语", "haw": "夏威夷语",
    "he": "希伯来语", "hi": "印地语", "hr": "克罗地亚语", "ht": "海地克里奥尔语",
    "hu": "匈牙利语", "hy": "亚美尼亚语", "id": "印尼语", "is": "冰岛语",
    "it": "意大利语", "ja": "日语", "jw": "爪哇语", "ka": "格鲁吉亚语",
    "kk": "哈萨克语", "km": "高棉语", "kn": "卡纳达语", "ko": "韩语", "la": "拉丁语",
    "lb": "卢森堡语", "ln": "林加拉语", "lo": "老挝语", "lt": "立陶宛语",
    "lv": "拉脱维亚语", "mg": "马达加斯加语", "mi": "毛利语", "mk": "马其顿语",
    "ml": "马拉雅拉姆语", "mn": "蒙古语", "mr": "马拉地语", "ms": "马来语",
    "mt": "马耳他语", "my": "缅甸语", "ne": "尼泊尔语", "nl": "荷兰语",
    "nn": "新挪威语", "no": "挪威语", "oc": "奥克语", "pa": "旁遮普语",
    "pl": "波兰语", "ps": "普什图语", "pt": "葡萄牙语", "ro": "罗马尼亚语",
    "ru": "俄语", "sa": "梵语", "sd": "信德语", "si": "僧伽罗语", "sk": "斯洛伐克语",
    "sl": "斯洛文尼亚语", "sn": "绍纳语", "so": "索马里语", "sq": "阿尔巴尼亚语",
    "sr": "塞尔维亚语", "su": "巽他语", "sv": "瑞典语", "sw": "斯瓦希里语",
    "ta": "泰米尔语", "te": "泰卢固语", "tg": "塔吉克语", "th": "泰语",
    "tk": "土库曼语", "tl": "他加禄语", "tr": "土耳其语", "tt": "鞑靼语",
    "uk": "乌克兰语", "ur": "乌尔都语", "uz": "乌兹别克语", "vi": "越南语",
    "yi": "意第绪语", "yo": "约鲁巴语", "zh": "中文（普通话）", "yue": "粤语",
}
WHISPER_LANGUAGE_CODES = frozenset(_NAMES)
_COMMON = ("ja", "zh", "yue", "en", "ko", "fr", "de", "es", "ru", "it", "pt", "th", "vi", "id", "ar")
STT_LANGUAGE_CATALOG = [
    {"code": "auto", "label": "自动检测", "common": True},
    *({"code": code, "label": _NAMES[code], "common": code in _COMMON}
      for code in (*_COMMON, *sorted(WHISPER_LANGUAGE_CODES.difference(_COMMON)))),
]
_ALIASES = {
    "chinese": "zh", "mandarin": "zh", "cn": "zh", "zh-cn": "zh", "zh-tw": "zh",
    "中文": "zh", "普通话": "zh", "cantonese": "yue", "zh-hk": "yue", "japanese": "ja",
    "jp": "ja", "english": "en", "korean": "ko", "kr": "ko", "french": "fr",
    "german": "de", "spanish": "es", "russian": "ru", "italian": "it", "portuguese": "pt",
    "thai": "th", "vietnamese": "vi", "indonesian": "id", "arabic": "ar", "jv": "jw",
    "afrikaans": "af", "amharic": "am", "assamese": "as", "azerbaijani": "az",
    "bashkir": "ba", "belarusian": "be", "bulgarian": "bg", "bengali": "bn",
    "tibetan": "bo", "breton": "br", "bosnian": "bs", "catalan": "ca", "czech": "cs",
    "welsh": "cy", "danish": "da", "greek": "el", "estonian": "et", "basque": "eu",
    "persian": "fa", "finnish": "fi", "faroese": "fo", "galician": "gl", "gujarati": "gu",
    "hausa": "ha", "hawaiian": "haw", "hebrew": "he", "hindi": "hi", "croatian": "hr",
    "haitian creole": "ht", "hungarian": "hu", "armenian": "hy", "icelandic": "is",
    "javanese": "jw", "georgian": "ka", "kazakh": "kk", "khmer": "km", "kannada": "kn",
    "latin": "la", "luxembourgish": "lb", "lingala": "ln", "lao": "lo", "lithuanian": "lt",
    "latvian": "lv", "malagasy": "mg", "maori": "mi", "macedonian": "mk", "malayalam": "ml",
    "mongolian": "mn", "marathi": "mr", "malay": "ms", "maltese": "mt", "myanmar": "my",
    "nepali": "ne", "dutch": "nl", "nynorsk": "nn", "norwegian": "no", "occitan": "oc",
    "punjabi": "pa", "polish": "pl", "pashto": "ps", "romanian": "ro", "sanskrit": "sa",
    "sindhi": "sd", "sinhala": "si", "slovak": "sk", "slovenian": "sl", "shona": "sn",
    "somali": "so", "albanian": "sq", "serbian": "sr", "sundanese": "su", "swedish": "sv",
    "swahili": "sw", "tamil": "ta", "telugu": "te", "tajik": "tg", "turkmen": "tk",
    "tagalog": "tl", "turkish": "tr", "tatar": "tt", "ukrainian": "uk", "urdu": "ur",
    "uzbek": "uz", "yiddish": "yi", "yoruba": "yo", "burmese": "my", "castilian": "es",
    "flemish": "nl", "filipino": "tl", "haitian": "ht", "moldavian": "ro", "moldovan": "ro",
    "valencian": "ca", "sinhalese": "si", "pushto": "ps", "panjabi": "pa", "farsi": "fa",
    **{item["label"]: item["code"] for item in STT_LANGUAGE_CATALOG},
}


def normalize_stt_language(value: str | None, *, engine: str = "auto") -> str:
    code = "auto" if value is None else str(value).strip().lower() or "auto"
    code = _ALIASES.get(code, code)
    if code != "auto" and code not in WHISPER_LANGUAGE_CODES:
        raise ValueError(f"不支持的识别语种：{code}")
    if engine == "sensevoice_onnx" and code not in ("zh", "yue", "ja", "en", "ko"):
        return "auto"
    return code


def resolve_detected_language(text: str, reported: str | None = "auto", *,
                              forced_language: str | None = None) -> str:
    forced = normalize_stt_language(forced_language)
    if forced != "auto":
        return forced
    language = normalize_stt_language(reported)
    if language in {"auto", "zh"} and re.search(r"[\u3040-\u30ff]", text):
        return "ja"
    if language == "auto" and re.search(r"[\u3400-\u9fff]", text):
        return "zh"
    return language


_WHISPER_PUNCTUATION_PROMPTS = {
    "ja": "以下は日本語の自然な会話です。句読点や感嘆符、疑問符を正しく付けてください。えっ、本当！？そうだよ。",
    "zh": "以下是自然的中文对话，请正确添加标点符号，包括逗号、句号、问号和感叹号。",
    "en": ("This is natural spoken dialogue with proper punctuation, including commas, periods, "
           "question marks, and exclamation marks."),
    "ko": "다음은 자연스러운 한국어 대화입니다. 쉼표, 마침표, 물음표, 느낌표를 정확히 붙여 주세요.",
}


def whisper_punctuation_prompt(language: str | None) -> str | None:
    """Leave detection and languages without a matching prompt unconditioned."""
    try:
        code = normalize_stt_language(language)
    except ValueError:
        return None
    return _WHISPER_PUNCTUATION_PROMPTS.get("zh" if code == "yue" else code)


_CJK_CHAR = re.compile(r"[\u3005\u3040-\u30ff\u3400-\u9fff\uff66-\uff9f]")
_CJK_MARKS = re.compile(r"[!?]+|,|\.{3,}|・{3,}")
_JA_EXCLAMATIONS = (
    "ないでよ", "やめてよ", "待って", "やばい", "ヤバい", "嘘でしょ", "嘘だ", "だめだよ",
    "ダメだよ", "無理だよ", "ひどい", "すごい", "やった", "しまった", "気をつけて", "頑張れ",
    "頑張って", "お願い", "助けて", "危ない", "ふざけないで", "信じられない",
)
_JA_WAIT = re.compile(r"(?:^|[、\s]|ちょっと)まって$")
_JA_QUESTION_ENDINGS = ("ですか", "ますか", "だろうか", "でしょうか", "っけ", "のか")
_JA_SOFT_QUESTION_ENDINGS = ("かな", "かなー", "でしょ", "でしょう")
_JA_QUESTION_WORD = re.compile(r"なんで|なぜ|どう|どこ|誰|だれ|何|なに|いつ|どれ|どの|いくら|どんな")
_ZH_EXCLAMATIONS = ("太好了", "救命", "天哪", "糟糕", "小心", "加油", "快点", "别走", "不要啊", "好厉害")
_ZH_QUESTION = re.compile(r"什么|怎么|为什么|哪里|哪儿|谁|多少|是不是|能不能|有没有|好不好|行不行")
_ZH_STATEMENT_PREFIX = re.compile(
    r"不管|无论|不论|没(?:有)?$"
    r"|^不(?:知道|清楚|确定)|(?:[我他她]们?|大家)(?:也|都|已经|还|并|想)?不?(?:知道|清楚|明白|记得|确定)"
)


def _normalize_cjk_marks(text: str, language: str) -> str:
    def replace(match: re.Match) -> str:
        mark = match[0]
        start, end = match.span()
        if end < len(text) and not (_CJK_CHAR.match(text, end) or (start and _CJK_CHAR.match(text, start - 1))):
            return mark
        if mark == ",":
            return "、" if language == "ja" else "，"
        if mark[0] in ".・":
            return "……"
        if mark == "?!":
            return "！？"
        return mark.replace("!", "！").replace("?", "？")

    return _CJK_MARKS.sub(replace, text)


def _is_chinese_question(text: str) -> bool:
    if text.endswith(("吗", "呢", "啥", "嘛", "咩", "嗎")):
        return True
    question = _ZH_QUESTION.search(text)
    if not question:
        return text.endswith("么")
    # Check the context of the first question word: 有没有什么办法 vs. 没有什么办法.
    return not (_ZH_STATEMENT_PREFIX.search(text[:question.start()])
                or text.startswith(("都", "也"), question.end()))


def _terminal_punctuation(text: str, language: str, *, has_period: bool = False) -> str:
    if language == "ko":
        return "?" if text.endswith(("까", "나요", "가요", "니", "냐")) else "."
    if language == "en":
        words = re.findall(r"\b[A-Za-z]+(?:['’-][A-Za-z]+)*\b", text)
        return "." if len(words) >= 2 and text[-1].isascii() and text[-1].isalnum() else ""

    if language == "ja":
        # 嘘でしょ is more specific than the question ending でしょ.
        if text.endswith(_JA_EXCLAMATIONS) or _JA_WAIT.search(text):
            return "！"
        if text.endswith(_JA_QUESTION_ENDINGS) and not text.endswith("ものか"):
            return "？"
        if not has_period and text.endswith(_JA_SOFT_QUESTION_ENDINGS):
            return "？"
        if text.endswith("の") and _JA_QUESTION_WORD.search(text):
            return "？"
    elif language in ("zh", "yue"):
        if text.endswith(_ZH_EXCLAMATIONS):
            return "！"
        if _is_chinese_question(text):
            return "？"
    return "。"


def normalize_transcript_punctuation(text: str, language: str | None = "auto", *, ensure_terminal: bool = True) -> str:
    """Normalize finished dialogue without changing punctuation inside embedded English or numbers."""
    text = text.strip()
    if not text:
        return ""
    language = resolve_detected_language(text, language)
    if language not in ("ja", "zh", "yue", "ko", "en"):
        return text

    body = text.rstrip("\"'”’」』）】》)]}").rstrip()
    closing = text[len(body):]
    ensure_terminal = ensure_terminal and any(char.isalpha() for char in body)
    if language in ("ja", "zh", "yue"):
        body = _normalize_cjk_marks(body, language)
        if ensure_terminal:
            body = body.rstrip("、，").rstrip()
        # Keep delimiters at odd indices so question words stay local to each clause.
        parts = re.split(r"([。！？…!?])", body)
        for i in range(1, len(parts), 2):
            if parts[i] == "。":
                parts[i] = _terminal_punctuation(parts[i - 1].strip(), language, has_period=True)
    else:
        parts = [body]
    if ensure_terminal and body[-1] not in "。！？….!?":
        parts.append(_terminal_punctuation(parts[-1].strip(), language))
    return "".join(parts) + closing
