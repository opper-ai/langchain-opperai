from importlib import metadata

from langchain_opperai.chat_models import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    ChatOpperAI,
    OpperProvider,
)

try:
    __version__ = metadata.version(__package__ or __name__)
except metadata.PackageNotFoundError:
    # Case where package metadata is not available.
    __version__ = ""
del metadata  # optional, avoids polluting the results of dir(__package__)

__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_MODEL",
    "ChatOpperAI",
    "OpperProvider",
    "__version__",
]
