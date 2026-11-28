"""Validated LoRA options shared by TTrain and the Synthtrain worker."""

DEFAULT_RANK = 16
RANKS = (4, 8, 16, 32, 64)
DEFAULT_LR = 0.0001
MIN_LR = 0.000001
MAX_LR = 0.01


def validate_train_options(model, raw=None):
    raw = {} if raw is None else raw
    if not isinstance(raw, dict) or set(raw) - {"rank", "learning_rate", "text_encoder", "blocks"}:
        raise ValueError("Ungültige erweiterte LoRA-Einstellungen.")
    rank = raw.get("rank", DEFAULT_RANK)
    if type(rank) is not int or rank not in RANKS:
        raise ValueError("Ungültiger LoRA-Rang.")
    rate = raw.get("learning_rate", DEFAULT_LR)
    if type(rate) not in (int, float) or not MIN_LR <= rate <= MAX_LR:
        raise ValueError("Die Lernrate muss zwischen 0,000001 und 0,01 liegen.")
    text_encoder = raw.get("text_encoder", False)
    if type(text_encoder) is not bool or (text_encoder and not model.get("train_text_encoder")):
        raise ValueError("Bei diesem Modell ist das Mittrainieren des Textencoders nicht verfügbar.")

    blocks = raw.get("blocks")
    if blocks is not None:
        groups = model.get("block_groups")
        if not groups or not isinstance(blocks, dict) or set(blocks) - set(groups):
            raise ValueError("Die manuelle Blockauswahl ist für dieses Modell nicht verfügbar.")
        selection = {}
        for group, count in groups.items():
            values = blocks.get(group, [])
            if not isinstance(values, list) or any(type(index) is not int or not 0 <= index < count for index in values):
                raise ValueError("Die Blockauswahl enthält eine ungültige Blocknummer.")
            selection[group] = sorted(set(values))
        if not any(selection.values()):
            raise ValueError("Wähle mindestens einen Block oder nutze die Standardauswahl.")
        blocks = selection
    return {"rank": rank, "learning_rate": rate, "text_encoder": text_encoder, "blocks": blocks}


def flux_target_modules(blocks):
    double = [f"transformer_blocks.{index}.attn.{layer}" for index in blocks["double"]
              for layer in ("to_q", "to_k", "to_v", "to_out.0")]
    single = [f"single_transformer_blocks.{index}.attn.{layer}" for index in blocks["single"]
              for layer in ("to_qkv_mlp_proj", "to_out")]
    return double + single

