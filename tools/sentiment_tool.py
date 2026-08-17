"""
Tool №1: Fine-tuned LM for sentiment analysis.

Logic:
1. Determine the language of the input text (first check for Cyrillic,
   and only then, if necessary, specify via langdetect).
2. Select the appropriate fine-tuned model:
   - English -> distilbert-base-uncased (fine-tuned)
   - Ukrainian -> xlm-roberta-base (fine-tuned)
3. Run the text through the model, normalize the label (LABEL_0/LABEL_1
   etc. -> "positive"/"negative") and return the result.

Models are loaded ONCE at program start (lazy singleton),
so as not to load weights for each tool call.
"""
import os
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

import re
from functools import lru_cache

from langchain.tools import tool
from langdetect import detect, LangDetectException
from transformers import pipeline
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()
hf_logging.disable_progress_bar()

import config

# Any Cyrillic letter in the text -> we consider the text to be Ukrainian.
_CYRILLIC_PATTERN = re.compile(r"[а-яіїєґ]", re.IGNORECASE)

# Normalization of model labels to human Ukrainian names.
_LABEL_TRANSLATIONS = {
    "LABEL_0": "Negative",
    "LABEL_1": "Positive",
}


def _translate_label(raw_label: str) -> str:
    """Converts the raw model label into a human name in Ukrainian."""
    return _LABEL_TRANSLATIONS.get(raw_label.upper(), raw_label)


@lru_cache(maxsize=2)
def _get_pipeline(model_path: str):
    """Caches the pipeline so that the model is loaded into memory only once."""
    return pipeline("text-classification", model=model_path, tokenizer=model_path)


def _detect_language(text: str) -> str:
    """
    Returns 'uk' for Ukrainian, 'en' for English.
    If there is Cyrillic in the text, it is automatically marked as 'uk'
    """
    if _CYRILLIC_PATTERN.search(text):
        return "uk"

    try:
        lang = detect(text)
    except LangDetectException:
        return "en"

    return "uk" if lang == "uk" else "en"


def _run_sentiment(text: str) -> str:
    lang = _detect_language(text)

    if lang == "uk":
        model_path = config.UA_SENTIMENT_MODEL_PATH
        lang_label = "Ukrainian"
    else:
        model_path = config.EN_SENTIMENT_MODEL_PATH
        lang_label = "English"

    clf = _get_pipeline(model_path)
    result = clf(text)[0]
    sentiment_label = _translate_label(result["label"])

    return (
        f"Text language: {lang_label}\n"
        f"Sentiment: {sentiment_label}\n"
        f"Model confidence: {result['score']:.2%}"
    )


@tool
def sentiment_analysis(text: str) -> str:
    """
    Determines the tone (positive/negative) of the given text.
    Automatically recognizes whether the text is in English or Ukrainian,
    and applies the appropriate fine-tuned model (distillert for English,
    xlm-roberta for Ukrainian).
    Use this tool when the user asks to assess the mood, tone,
    emotional tone or sentiment of some text/review/message.

    Argument text: the text whose tone you want to determine.
    """
    return _run_sentiment(text)
