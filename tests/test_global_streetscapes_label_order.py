"""Label order of the Global Streetscapes classifiers.

Expected values are the "class_mapping" dictionaries stored in the checkpoints on
Hugging Face (pihalf/gss-models), read with
torch.load(path, map_location="cpu")["class_mapping"]. ZenSVI keeps its own label
names for the binary classifiers ("False"/"True" for the checkpoints' "no"/"yes").
"""

from zensvi.cv.classification.utils.global_streetscapes import (
    glare_dict2idx,
    lighting_dict2idx,
    panorama_dict2idx,
    platform_dict2idx,
    quality_dict2idx,
    reflection_dict2idx,
    view_direction_dict2idx,
    weather_dict2idx,
)

CHECKPOINT_CLASS_MAPPING = {
    "weather": {"clear": 0, "cloudy": 1, "snowy": 2, "foggy": 3, "rainy": 4},
    "lighting": {"day": 0, "night": 1, "dusk/dawn": 2},
    "platform": {
        "walking surface": 0,
        "driving surface": 1,
        "cycling surface": 2,
        "fields": 3,
        "railway": 4,
        "tunnel": 5,
    },
    "quality": {"good": 0, "very poor": 1, "slightly poor": 2},
    "view_direction": {"front/back": 0, "side": 1},
}

ZENSVI_DICTS = {
    "weather": weather_dict2idx,
    "lighting": lighting_dict2idx,
    "platform": platform_dict2idx,
    "quality": quality_dict2idx,
    "view_direction": view_direction_dict2idx,
}


def test_multiclass_index_order_matches_checkpoints():
    for name, expected in CHECKPOINT_CLASS_MAPPING.items():
        d = ZENSVI_DICTS[name]
        assert d["label2index"] == expected, name
        assert d["index2label"] == {i: label for label, i in expected.items()}, name


def test_binary_index_order_matches_checkpoints():
    # checkpoints: glare and reflection {"no": 0, "yes": 1}; panorama {False: 0, True: 1}
    for d in (glare_dict2idx, reflection_dict2idx, panorama_dict2idx):
        assert d["index2label"] == {0: "False", 1: "True"}
