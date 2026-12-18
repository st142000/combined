"""Hierarchical DAG/tree layout and procedural constructors for NetworkTree."""

from typing import List


class _NetworkLayoutMixin:
    """Provides hierarchy inference and procedural tree/progression graph builders."""

    def _compute_hierarchy(self):
        """
        Determines topological depth level (0, 1, 2, ...) for each node.
        Level 0 corresponds to root(s) (in-degree == 0, or highest y-coordinate).
        Successive child nodes are assigned deeper levels via DAG longest path.
        """
        all_nodes = list(self.nodes.keys())
        if not all_nodes:
            self._node_levels = {}
            self._max_level = 0
            return

        in_degree = {n: 0 for n in all_nodes}
        adj = {n: [] for n in all_nodes}
        for u, v in self.edges:
            if u in in_degree and v in in_degree:
                adj[u].append(v)
                in_degree[v] += 1

        roots = [n for n in all_nodes if in_degree[n] == 0]
        if not roots:
            roots = [max(
                all_nodes,
                key=lambda n: self.nodes[n][1] if isinstance(self.nodes.get(n), (list, tuple)) and len(self.nodes[n]) >= 2 else 0,
            )]

        node_levels = {r: 0 for r in roots}
        queue = [(r, 0) for r in roots]
        visited_counts = {n: 0 for n in all_nodes}
        max_allowed = len(all_nodes)
        while queue:
            curr, lvl = queue.pop(0)
            for nxt in adj.get(curr, []):
                nxt_lvl = lvl + 1
                visited_counts[nxt] += 1
                if visited_counts[nxt] <= max_allowed and (nxt not in node_levels or node_levels[nxt] < nxt_lvl):
                    node_levels[nxt] = nxt_lvl
                    queue.append((nxt, nxt_lvl))

        for n in all_nodes:
            if n not in node_levels:
                node_levels[n] = 0

        self._node_levels = node_levels
        self._max_level = max(node_levels.values()) if node_levels else 0

    @staticmethod
    def _build_tree_layout(nodes_input, edges_input):
        """Internal helper to build tree layout."""
        edges = []
        all_nodes = set()
        adj = {}
        if isinstance(nodes_input, dict) and any(isinstance(v, (list, tuple, set)) for v in nodes_input.values()):
            for u, nbrs in nodes_input.items():
                all_nodes.add(u)
                adj.setdefault(u, [])
                for v in nbrs:
                    edges.append((u, v))
                    all_nodes.add(v)
                    adj[u].append(v)
        elif edges_input:
            edges = list(edges_input)
            for u, v in edges:
                all_nodes.add(u)
                all_nodes.add(v)
                adj.setdefault(u, []).append(v)
        else:
            return {}, []

        in_degree = {n: 0 for n in all_nodes}
        for u, v in edges:
            in_degree[v] = in_degree.get(v, 0) + 1

        roots = [n for n in all_nodes if in_degree[n] == 0]
        if not roots and all_nodes:
            roots = [list(all_nodes)[0]]

        levels = {}
        queue = [(r, 0) for r in roots]
        visited = set(roots)
        while queue:
            curr, depth = queue.pop(0)
            levels.setdefault(depth, []).append(curr)
            for nxt in adj.get(curr, []):
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append((nxt, depth + 1))

        unvisited = all_nodes - visited
        if unvisited:
            max_d = max(levels.keys()) + 1 if levels else 0
            levels[max_d] = list(unvisited)

        max_depth = max(levels.keys()) if levels else 1
        node_coords = {}
        for d, row_nodes in levels.items():
            y = 1.0 - 2.0 * (d / max(1, max_depth))
            n_in_row = len(row_nodes)
            for i, nid in enumerate(row_nodes):
                x = -1.0 + 2.0 * (i + 0.5) / n_in_row
                node_coords[nid] = (x, y)
        return node_coords, edges

    @classmethod
    def from_progression(cls, func, start_n: int, end_n: int, **kwargs):
        """From progression."""
        nodes = {}
        y_vals = [func(n) for n in range(start_n, end_n + 1)]
        y_min, y_max = min(y_vals), max(y_vals)
        if y_min == y_max:
            y_min, y_max = y_min - 1, y_max + 1
        for n, y in zip(range(start_n, end_n + 1), y_vals):
            nodes[n] = (n, y)

        kwargs.setdefault("axes_duration", 0.6)
        obj = cls(nodes=nodes, edges=[], x_min=start_n, x_max=end_n, y_min=y_min, y_max=y_max, **kwargs)
        obj.is_progression = True
        obj.show_x_axis = True
        obj.show_y_axis = True
        return obj

    @classmethod
    def from_n_ary_tree(cls, branches_per_level: List[int], **kwargs):
        """From n ary tree."""
        nodes = {"root": (0.0, 1.0)}
        edges = []
        depth = len(branches_per_level)
        current_level_nodes = ["root"]
        for level, branches in enumerate(branches_per_level):
            next_level_nodes = []
            y = 1.0 - 2.0 * ((level + 1) / max(1, depth))
            total_next = len(current_level_nodes) * branches
            for i, parent_id in enumerate(current_level_nodes):
                for b in range(branches):
                    child_idx = i * branches + b
                    child_id = f"{parent_id}-{b}"
                    nodes[child_id] = (-1.0 + 2.0 * (child_idx + 0.5) / total_next, y)
                    edges.append((parent_id, child_id))
                    next_level_nodes.append(child_id)
            current_level_nodes = next_level_nodes
        return cls(nodes=nodes, edges=edges, x_min=-1.0, x_max=1.0, y_min=-1.0, y_max=1.0, **kwargs)


__all__ = ["_NetworkLayoutMixin"]
