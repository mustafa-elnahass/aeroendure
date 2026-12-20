# -*- coding: utf-8 -*-
"""Paper reproduction package (AeroEndure 2.5).

Self-contained re-implementations of the experiments of five publications,
driven from the GUI tab "Paper Reproduction" or ``python -m aeroendure.repro``.
Every result is compared with the published numbers and carries a status
(exact / model / protocol / stand-in / reference / not reproduced).
"""
from aeroendure.repro.common import (Comparison, ReproResult, Table, STATUS_EXACT, STATUS_MODEL,
                                     STATUS_PROTOCOL, STATUS_STANDIN, STATUS_REFERENCE,
                                     STATUS_NOT_REPRODUCED, STATUS_LABEL)

__all__ = ["Comparison", "ReproResult", "Table", "STATUS_EXACT", "STATUS_MODEL", "STATUS_PROTOCOL",
           "STATUS_STANDIN", "STATUS_REFERENCE", "STATUS_NOT_REPRODUCED", "STATUS_LABEL"]
