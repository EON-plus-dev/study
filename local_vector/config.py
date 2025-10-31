class Config:
    model_name = "xx_sent_ud_sm"
    k = 5
    semantic_weight = 0.5
    keyword_weight = 0.3
    language_weight = 0.2
    combination_weight = 0.2
    max_languages = 10
    min_documents = 1
    max_combo_length = 4
    combo_multiplier = 2
    k_multiplier = 3
    length_bonus_multiplier = 0.5
    keyword_max_length = 4
    min_confidence = 0.6
    chunk_size = 500
    max_workers = 4

config = Config()