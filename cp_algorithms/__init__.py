"""cp-algorithms: a tested library of algorithms and data structures for competitive programming."""
from . import catalog, dp, ds, flow, geometry, graph, numtheory, strings, trees
from .ds import DSU, Fenwick, LazySegmentTree, RangeFenwick, RollbackDSU, SegmentTree, SortedList, SparseTable, XorTrie
from .flow import MaxFlow, MinCostFlow, hopcroft_karp, hungarian
from .strings import AhoCorasick, RollingHash
from .trees import HLD, LCA

__version__ = "0.1.0"
