MAX_STEPS = 5

UNKNOWN = "I don't know — not in my notes."

OUT_OF_SCOPE_WORDS = [
    "stock", "tesla", "weather", "cricket", "football", "movie",
    "recipe", "horoscope", "lottery", "bitcoin", "price of",
    "tomorrow", "news today", "who won", "election",
]


def is_in_scope(question):
    lowered = question.lower()
    for word in OUT_OF_SCOPE_WORDS:
        if word in lowered:
            return False
    return True


def check_step_limit(step):
    return step <= MAX_STEPS
