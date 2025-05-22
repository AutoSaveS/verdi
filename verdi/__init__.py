"""VERDI: proxy-label construction, data processing and the three-stage model.

``labels`` and ``data`` implement the operational definitions and processing
rules of Sections 2.2-2.3 and Supplementary Section S4; ``model`` implements
the architecture of Sections 2.4-2.5 and Supplementary Sections S1 and S8.
``config`` holds the typed, validated settings of a run, and ``errors`` the
exception types every module raises.
"""

__version__ = "0.1.0"

#: Study cities.
CITIES = ("nyc", "paris", "melbourne")
