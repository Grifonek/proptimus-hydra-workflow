"""Public API of the workflow for the web app.

The web app runs the workflow only through the ``hydra-workflow`` command; this
module is the only one it imports, for checks it runs on every request
(histidine tautomers shown and validated by the API). It also offers readers of
the mmCIF result the bond orders of _struct_conn rows, which biotite ignores,
the codes of the run log's WARNING and ERROR events (EventCode) and the wiki
links of those codes and of the settings (warning_doc_url, settings_doc_url).
Everything else in the package is internal.
"""

from hydra_workflow.output_layout import HISTIDINE_TAUTOMERS_FILENAME
from hydra_workflow.services.event_codes import ALL_EVENT_CODES, EventCode
from hydra_workflow.services.histidine_tautomers import (
    histidine_h_atom,
    histidine_rings,
    parse_histidine_tautomers,
    substituted_ring_nitrogen,
)
from hydra_workflow.services.struct_conn_orders import apply_struct_conn_bond_orders
from hydra_workflow.wiki_links import WIKI_BASE_URL, settings_doc_url, warning_doc_url

__all__ = [
    "ALL_EVENT_CODES",
    "EventCode",
    "HISTIDINE_TAUTOMERS_FILENAME",
    "WIKI_BASE_URL",
    "apply_struct_conn_bond_orders",
    "histidine_h_atom",
    "histidine_rings",
    "parse_histidine_tautomers",
    "settings_doc_url",
    "substituted_ring_nitrogen",
    "warning_doc_url",
]
