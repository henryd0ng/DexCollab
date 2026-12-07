"""Six independently parameterized policies communicating over a fixed anatomical graph."""

import math
from itertools import pairwise

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from dexcollab.envs.inspect_model import AGENTS
from dexcollab.envs.topology import adjacency_matrix, communication_scalars, edge_count
from dexcollab.models.monolithic import goal_features


class _NodeLinear(nn.Module):
    """One affine transform per anatomical node, evaluated as one batched GEMM."""

    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(len(AGENTS), in_features, out_features))
        self.bias = nn.Parameter(torch.empty(len(AGENTS), 1, out_features))
        bound = 1 / math.sqrt(in_features)
        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        # Node is the GEMM batch axis; no weight or activation mixes across this axis.
        return torch.baddbmm(self.bias, x, self.weight)


def _node_mlp(width, hidden):
    layers = []
    for next_width in hidden:
        layers.extend((_NodeLinear(width, next_width), nn.ReLU()))
        width = next_width
    return nn.Sequential(*layers), width


class GraphActor(nn.Module):
    """Decentralized Gaussian policies with synchronous mean aggregation.

    The centralized training adapter gathers an allowlist of normalized features
    for each node. Deployment can call forward_local on those same local features,
    or prepare_local on actual local GoalEnv observations and frozen statistics.
    """

    def __init__(
        self,
        spec,
        topology,
        obs_regime="shared",
        mask_touch=False,
        local_enc_dims=(64, 64),
        msg_dim=16,
        head_hidden_dims=(64,),
        message_rounds=1,
        aggregation="mean",
        topology_edges=None,
        msg_spectral_norm=False,
    ):
        super().__init__()
        if obs_regime not in ("shared", "hub_only") or aggregation != "mean":
            raise ValueError("Expected shared or hub_only observations and mean aggregation")
        if (
            not local_enc_dims
            or min((*local_enc_dims, *head_hidden_dims, msg_dim)) < 1
            or message_rounds < 0
        ):
            raise ValueError("Invalid graph actor widths or message rounds")
        self.topology, self.obs_regime, self.mask_touch = topology, obs_regime, mask_touch
        self.msg_spectral_norm = bool(msg_spectral_norm)
        self.msg_dim, self.message_rounds = msg_dim, message_rounds
        self.local_enc_dims, self.head_hidden_dims = tuple(local_enc_dims), tuple(head_hidden_dims)
        self.feature_dim = spec.observation_dim + spec.goal_dim + 4
        self.local_indices = {}
        self.action_widths = []
        touch_slots = []
        xml_indices = []
        for i, name in enumerate(AGENTS):
            node = spec.nodes[name]
            indices = node.qpos_indices + node.qvel_indices + node.touch_indices
            if obs_regime == "shared" or name == "palm_wrist":
                indices += tuple(range(spec.pose_slice.start, spec.pose_slice.stop))
                indices += tuple(range(spec.observation_dim, self.feature_dim))
            self.local_indices[name] = indices
            touch_slots.append(node.local_touch_slice)
            self.action_widths.append(len(node.action_indices))
            xml_indices.extend((xml_id, i, j) for j, xml_id in enumerate(node.action_indices))
        self.local_widths = tuple(len(v) for v in self.local_indices.values())
        self.input_width = max(self.local_widths)
        self.output_width = max(self.action_widths)
        columns, masks = [], []
        for i, name in enumerate(AGENTS):
            row = list(self.local_indices[name])
            missing = self.input_width - len(row)
            # An appended constant column supplies padding, including for anomalous NaN inputs.
            mask = [False] * len(row) + [True] * missing
            if mask_touch:
                touch = touch_slots[i]
                mask[touch] = [True] * (touch.stop - touch.start)
            row += [self.feature_dim] * missing
            columns += [self.feature_dim if masked else col for col, masked in zip(row, mask)]
            masks.append(mask)
        self.register_buffer("input_columns", torch.tensor(columns, dtype=torch.long))
        self.register_buffer("local_zero_mask", torch.tensor(masks, dtype=torch.bool))
        output_columns = [i * self.output_width + j for _, i, j in sorted(xml_indices)]
        self.register_buffer("output_columns", torch.tensor(output_columns, dtype=torch.long))

        links = adjacency_matrix(topology, edges=topology_edges)
        # JSON-compatible explicit edges make custom checkpoints independent of external logs.
        self.topology_edges = (
            [[int(i), int(j)] for i, j in zip(*np.nonzero(np.triu(links, 1)), strict=True)]
            if topology_edges is not None or topology.startswith("jacobian_mst_")
            else None
        )
        receivers, senders = np.nonzero(links)
        self.register_buffer("receivers", torch.from_numpy(receivers))
        self.register_buffer("senders", torch.from_numpy(senders))
        inverse_degree = 1 / np.maximum(links.sum(axis=-1), 1)
        self.register_buffer(
            "mean_factor", torch.tensor(inverse_degree, dtype=torch.float32).view(-1, 1, 1)
        )
        self.exchange = bool(len(senders) and message_rounds)
        self.encoder, embed_dim = _node_mlp(self.input_width, local_enc_dims)
        head_in = embed_dim + (msg_dim if self.exchange else 0)
        self.messages = _NodeLinear(embed_dim, msg_dim) if self.exchange else None
        self.recurrent = (
            _NodeLinear(head_in, embed_dim) if self.exchange and message_rounds > 1 else None
        )
        self.head, head_out = _node_mlp(head_in, head_hidden_dims)
        self.mu = _NodeLinear(head_out, self.output_width)
        self.log_std = _NodeLinear(head_out, self.output_width)
        nn.init.uniform_(self.mu.weight, -0.003, 0.003)
        nn.init.zeros_(self.mu.bias)
        nn.init.uniform_(self.log_std.weight, -0.003, 0.003)
        nn.init.constant_(self.log_std.bias, -1.0)
        self.project_messages_()

    @torch.no_grad()
    def project_messages_(self):
        """Project each independent message matrix to spectral norm at most one.

        The learner calls this after every optimizer update, outside CUDA capture:
        exact SVD uses a synchronization unsupported during capture. Forward and
        deployment retain the original batched GEMM, with no approximation or
        extra inference work. This is a projected parameter constraint, not an
        SVD-differentiated reparameterization. Default-off is an exact no-op.
        """
        if self.msg_spectral_norm and self.messages is not None:
            weight = self.messages.weight
            # QR-based CUDA SVD is exact and faster here than the default Jacobi driver.
            driver = "gesvd" if weight.is_cuda else None
            singular = torch.linalg.svdvals(weight, driver=driver)[..., 0]
            # Small roundoff margin keeps float32 reconstruction inside the unit ball.
            scale = (singular * (1 + 16 * torch.finfo(weight.dtype).eps)).clamp_min(1)
            weight.div_(scale[:, None, None])
        return self

    def _project(self, state):
        if state.shape[-1] != self.feature_dim:
            raise ValueError(f"Expected normalized state width {self.feature_dim}")
        flat = F.pad(state.reshape(-1, self.feature_dim), (0, 1))
        packed = flat.index_select(1, self.input_columns)
        return packed.reshape(-1, len(AGENTS), self.input_width).transpose(0, 1)

    def prepare_local(self, observations, normalizer):
        """Construct normalized local features from six raw B1 tensors on the actor's device.

        Only a node authorized to see pose and goal forms their relative rotation.
        Frozen training moments are constant local inference parameters.
        """
        local = {}
        for i, name in enumerate(AGENTS):
            x = observations[name]
            if self.obs_regime == "shared" or name == "palm_wrist":
                extra = goal_features(x[..., :0], x[..., -14:-7], x[..., -7:])[..., -4:]
                x = torch.cat((x, extra), dim=-1)
            idx = list(self.local_indices[name])
            if x.shape[-1] != len(idx):
                raise ValueError(f"Unexpected deployed observation width for {name}")
            value = ((x - normalizer.offset[idx]) * normalizer.inv_std[idx]).clamp(
                -normalizer.clip, normalizer.clip
            )
            local[name] = value.masked_fill(self.local_zero_mask[i, : len(idx)], 0)
        return local

    def _pack_local(self, local):
        if set(local) != set(AGENTS):
            raise ValueError("Expected exactly the six anatomical node observations")
        batch_shape = local[AGENTS[0]].shape[:-1]
        rows = []
        for name, width in zip(AGENTS, self.local_widths):
            if local[name].shape != (*batch_shape, width):
                raise ValueError(f"Unexpected local observation shape for {name}")
            rows.append(F.pad(local[name].reshape(-1, width), (0, self.input_width - width)))
        packed = torch.stack(rows).masked_fill(self.local_zero_mask[:, None, :], 0)
        return packed, batch_shape

    def _hidden(self, local):
        encoded = self.encoder(local)
        if self.exchange:
            for step in range(self.message_rounds):
                sent = self.messages(encoded)
                incoming = torch.zeros_like(sent).index_add(
                    0, self.receivers, sent.index_select(0, self.senders)
                )
                fused = torch.cat((encoded, incoming * self.mean_factor), dim=-1)
                encoded = self.recurrent(fused).relu() if step + 1 < self.message_rounds else fused
        return self.head(encoded)

    def _xml_order(self, values, batch_shape):
        flat = values.transpose(0, 1).reshape(-1, len(AGENTS) * self.output_width)
        return flat.index_select(-1, self.output_columns).reshape(*batch_shape, -1)

    def _action(self, packed, batch_shape, stochastic):
        hidden = self._hidden(packed)
        mean = self._xml_order(self.mu(hidden), batch_shape)
        if not stochastic:
            return mean.tanh()
        log_std = self._xml_order(self.log_std(hidden), batch_shape).clamp(-5.0, 2.0)
        noise = torch.randn_like(mean)
        raw_action = mean + noise * log_std.exp()
        log_normal = -0.5 * (noise.square() + math.log(2 * math.pi)) - log_std
        log_jacobian = 2 * (math.log(2) - raw_action - F.softplus(-2 * raw_action))
        return raw_action.tanh(), (log_normal - log_jacobian).sum(dim=-1, keepdim=True)

    def forward(self, state):
        return self._action(self._project(state), state.shape[:-1], False)

    def sample(self, state):
        return self._action(self._project(state), state.shape[:-1], True)

    def distribution(self, state):
        """Pre-tanh independent Gaussian parameters in the official XML action order."""
        hidden = self._hidden(self._project(state))
        mean = self._xml_order(self.mu(hidden), state.shape[:-1])
        log_std = self._xml_order(self.log_std(hidden), state.shape[:-1]).clamp(-5.0, 2.0)
        return mean, log_std

    def forward_local(self, local):
        """Run from six normalized local tensors, returning actions in MuJoCo order."""
        return self._action(*self._pack_local(local), False)

    def sample_local(self, local):
        return self._action(*self._pack_local(local), True)

    def compute_counts(self):
        """Count all allocated parameters and dense GEMM work per sample (two FLOPs/MAC).

        Useful counts exclude zero-padded first-layer inputs and discarded output rows.
        Activations, bias additions, routing, normalization and sampling are not dense MACs.
        """
        hidden = self.local_enc_dims[-1]
        head_in = hidden + (self.msg_dim if self.exchange else 0)
        nodes = {}
        for i, name in enumerate(AGENTS):
            costs = {}
            for prefix, inputs, outputs in (
                ("", self.input_width, self.output_width),
                ("useful_", self.local_widths[i], self.action_widths[i]),
            ):
                widths = (inputs, *self.local_enc_dims)
                # Entries are (input width, output width, applications in one forward).
                layers = [(a, b, 1) for a, b in pairwise(widths)]
                if self.exchange:
                    layers.append((hidden, self.msg_dim, self.message_rounds))
                    if self.recurrent is not None:
                        layers.append((head_in, hidden, self.message_rounds - 1))
                widths = (head_in, *self.head_hidden_dims)
                layers.extend((a, b, 1) for a, b in pairwise(widths))
                layers.append((widths[-1], outputs, 1))
                flops = sum(2 * a * b * n for a, b, n in layers)
                costs[prefix + "deterministic_flops"] = flops
                costs[prefix + "stochastic_flops"] = flops + 2 * widths[-1] * outputs
                costs[prefix + "parameters"] = (
                    sum((a + 1) * b for a, b, _ in layers) + (widths[-1] + 1) * outputs
                )
            nodes[name] = costs
        counts = {key: sum(row[key] for row in nodes.values()) for key in nodes[AGENTS[0]]}
        counts["total_parameters"] = counts.pop("parameters")
        scalars = communication_scalars(
            self.topology, self.msg_dim, self.message_rounds, edges=self.topology_edges
        )
        return {
            **counts,
            "nodes": nodes,
            "communication_scalars": scalars,
            "communication_bits": 32 * scalars,
            "undirected_edges": edge_count(self.topology, edges=self.topology_edges),
            "message_rounds": self.message_rounds,
            "msg_dim": self.msg_dim,
        }
