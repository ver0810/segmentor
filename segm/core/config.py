import yaml
from pathlib import Path
import os


def load_config():
    """Load configuration - returns empty dict if config.yml not found."""
    config_path = Path(__file__).parent / "config.yml"
    if config_path.exists():
        return yaml.load(open(config_path, "r"), Loader=yaml.FullLoader)
    return {}


def check_os_environ(key, use):
    if key not in os.environ:
        raise ValueError(
            f"{key} is not defined in the os variables, it is required for {use}."
        )


def dataset_dir():
    # Try different common locations
    home = Path.home()
    # Add local project 'Dataset' directory as a possible location
    project_root = Path(__file__).parent.parent.parent
    possible_paths = [
        project_root / "Dataset",
        home / "DATA",
        home / "data",
        home / "Datasets",
        Path("/DATA"),
    ]
    for path in possible_paths:
        if path.exists():
            return str(path)
    # Default to first location
    return str(possible_paths[0])
