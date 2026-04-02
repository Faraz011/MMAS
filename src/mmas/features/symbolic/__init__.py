"""Symbolic feature extraction (Branch B)."""

# Lazy imports to avoid loading basic_pitch/TensorFlow on module init
def __getattr__(name):
    """Lazy load modules to avoid TensorFlow import at module init."""
    if name == 'extract_note_density':
        from .midi import extract_note_density as func
        return func
    elif name == 'get_midi':
        from .midi import get_midi as func
        return func
    elif name == 'extract_harmonic_features':
        from .harmonic import extract_harmonic_features as func
        return func
    elif name == 'extract_rhythm_features':
        from .rhythm import extract_rhythm_features as func
        return func
    elif name == 'extract_melodic_contour':
        from .melodic import extract_melodic_contour as func
        return func
    elif name == 'extract_chroma_features':
        from .chroma import extract_chroma_features as func
        return func
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    'extract_note_density',
    'get_midi',
    'extract_harmonic_features',
    'extract_rhythm_features',
    'extract_melodic_contour',
    'extract_chroma_features',
]
