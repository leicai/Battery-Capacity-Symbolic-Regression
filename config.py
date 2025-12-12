import os
import yaml
from easydict import EasyDict

def cfg_from_yaml_file(cfg_file, config):
    base_dir = os.path.dirname(os.path.abspath(__file__))

    if not cfg_file.startswith("cfgs"):
        cfg_path = os.path.join(base_dir, "cfgs", cfg_file)
    else:
        cfg_path = os.path.join(base_dir, cfg_file)

    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    with open(cfg_path, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f)
        merge_new_config(config, EasyDict(data))

    return config


def merge_new_config(config, new_config):
    for key, val in new_config.items():
        if isinstance(val, dict):
            if key not in config:
                config[key] = EasyDict()
            merge_new_config(config[key], val)
        else:
            config[key] = val
    return config


cfg = EasyDict()
