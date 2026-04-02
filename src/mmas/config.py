from dataclasses import dataclass


@dataclass(frozen=True)
class MMASConfig:
    test_mode: bool = False
    test_count: int = 10
    deam_root: str = "deam_data"
    midi_cache_dir: str = "mmas_midi_cache"
