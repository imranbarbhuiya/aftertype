"""Settings for the multi-sentence model."""

PAD, PERIOD, UNKNOWN = range(3)
VOCAB = 1026  # 1,023 words plus padding, period and unknown input
CONTEXT = 8
ORDERS = (2, 3)
LIMIT = 26
PROMPT = r"[a-zA-Z., ]*[a-zA-Z.][a-zA-Z., ]*"
MAX_CHARS = 120
