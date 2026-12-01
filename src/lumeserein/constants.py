LABELS = ("negative", "neutral", "positive")
LABEL_IDS = {label: index for index, label in enumerate(LABELS)}
LABEL_ZH = dict(zip(LABELS, ("负面", "中性", "正面")))
SPLITS = ("train", "val", "test")
MANIFEST_VERSION = 1
RUN_VERSION = 1
