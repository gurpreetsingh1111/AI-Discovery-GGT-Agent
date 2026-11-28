# Gauge-Geometric Transformer (GGT) architecture
# (extracted from notebook cell 3; logic unchanged)
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class GGTConfig:
    def __init__(
        self,
        vocab_size=4000,
        d_model=128,
        n_heads=4,
        n_layers=3,
        d_ff=512,
        max_seq_len=256,
        gauge_group_dim=8,
        dropout=0.0,
        flow_dt=0.05,
        yang_mills_coeff=0.0,
        curvature_reg_coeff=0.0,
        metric_eps=0.001,
        mix_init_bias=0.0,
        use_geodesic=True,
        use_gate=True,
    ):
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.d_ff = d_ff
        self.max_seq_len = max_seq_len
        self.gauge_group_dim = gauge_group_dim
        self.dropout = dropout
        self.flow_dt = flow_dt
        self.yang_mills_coeff = yang_mills_coeff
        self.curvature_reg_coeff = curvature_reg_coeff
        self.metric_eps = metric_eps
        self.mix_init_bias = mix_init_bias
        self.use_geodesic = use_geodesic
        self.use_gate = use_gate
        self.d_head = d_model // n_heads

        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")

    def as_dict(self):
        return dict(self.__dict__)


class RiemannianMetricField(nn.Module):
    def __init__(self, d_model, metric_rank=None, eps=0.001):
        super().__init__()

        self.d_model = d_model
        self.rank = metric_rank or min(16, d_model)
        self.eps = eps

        self.to_chol = nn.Sequential(
            nn.Linear(d_model, 4 * self.rank),
            nn.GELU(),
            nn.Linear(4 * self.rank, self.rank * self.rank),
        )

    def forward(self, x):
        shape = x.shape[:-1]

        l_flat = self.to_chol(x)

        l = l_flat.view(
            *shape,
            self.rank,
            self.rank
        )

        l = torch.tril(l)

        diagonal = torch.diagonal(
            l,
            dim1=-2,
            dim2=-1
        )

        diagonal = F.softplus(diagonal) + self.eps

        l = (
            l
            - torch.diag_embed(
                torch.diagonal(
                    l,
                    dim1=-2,
                    dim2=-1
                )
            )
            + torch.diag_embed(diagonal)
        )

        return l @ l.transpose(-1, -2)


def geodesic_distance_approx(xi, xj, g_at_mid):
    diff = xi - xj

    quad = torch.einsum(
        "...i,...ij,...j->...",
        diff,
        g_at_mid,
        diff
    )

    quad = torch.clamp(
        quad,
        min=1e-8
    )

    return torch.sqrt(quad)


def _permute_last3(tensor, order):
    nd = tensor.dim()

    lead = list(range(nd - 3))

    last3 = [
        nd - 3 + index
        for index in order
    ]

    return tensor.permute(
        *lead,
        *last3
    )


def christoffel_symbols(g_fn, x):
    with torch.enable_grad():

        x = x.detach().requires_grad_(True)

        g = g_fn(x)

        rank = g.shape[-1]

        batch_shape = g.shape[:-2]

        dg = torch.zeros(
            *batch_shape,
            rank,
            rank,
            rank,
            device=x.device,
            dtype=x.dtype
        )

        for a in range(rank):
            for b in range(rank):

                grad_ab = torch.autograd.grad(
                    g[..., a, b].sum(),
                    x,
                    create_graph=True,
                    retain_graph=True
                )[0]

                dg[..., a, b, :] = grad_ab

        identity = torch.eye(
            rank,
            device=x.device,
            dtype=x.dtype
        )

        g_inv = torch.linalg.inv(
            g + 1e-4 * identity
        )

        term1 = _permute_last3(
            dg,
            (2, 0, 1)
        )

        term2 = _permute_last3(
            dg,
            (0, 2, 1)
        )

        bracket = (
            term1
            + term2
            - dg
        )

        gamma = 0.5 * torch.einsum(
            "...ls,...mns->...lmn",
            g_inv,
            bracket
        )

        return gamma


def ricci_tensor_and_scalar(g_fn, x):
    with torch.enable_grad():

        x = x.detach().requires_grad_(True)

        g = g_fn(x)

        rank = g.shape[-1]

        batch_shape = g.shape[:-2]

        identity = torch.eye(
            rank,
            device=x.device,
            dtype=x.dtype
        )

        g_inv = torch.linalg.inv(
            g + 1e-4 * identity
        )

        dg = torch.zeros(
            *batch_shape,
            rank,
            rank,
            rank,
            device=x.device,
            dtype=x.dtype
        )

        for a in range(rank):
            for b in range(rank):

                grad_ab = torch.autograd.grad(
                    g[..., a, b].sum(),
                    x,
                    create_graph=True,
                    retain_graph=True
                )[0]

                dg[..., a, b, :] = grad_ab

        term1 = _permute_last3(
            dg,
            (2, 0, 1)
        )

        term2 = _permute_last3(
            dg,
            (0, 2, 1)
        )

        gamma = 0.5 * torch.einsum(
            "...ls,...mns->...lmn",
            g_inv,
            term1 + term2 - dg
        )

        dgamma = torch.zeros(
            *batch_shape,
            rank,
            rank,
            rank,
            rank,
            device=x.device,
            dtype=x.dtype
        )

        for l in range(rank):
            for m in range(rank):
                for n in range(rank):

                    grad_lmn = torch.autograd.grad(
                        gamma[..., l, m, n].sum(),
                        x,
                        create_graph=True,
                        retain_graph=True
                    )[0]

                    dgamma[..., l, m, n, :] = grad_lmn

        ricci_term1 = torch.einsum(
            "...lmnl->...mn",
            dgamma
        )

        ricci_term2 = torch.einsum(
            "...lmln->...mn",
            dgamma
        )

        w = torch.einsum(
            "...lls->...s",
            gamma
        )

        ricci_term3 = torch.einsum(
            "...s,...smn->...mn",
            w,
            gamma
        )

        ricci_term4 = torch.einsum(
            "...lns,...sml->...mn",
            gamma,
            gamma
        )

        ricci = (
            ricci_term1
            - ricci_term2
            + ricci_term3
            - ricci_term4
        )

        ricci_scalar = torch.einsum(
            "...mn,...mn->...",
            g_inv,
            ricci
        )

        return ricci, ricci_scalar


class GaugeConnection(nn.Module):
    def __init__(
        self,
        d_head,
        n_generators=8
    ):
        super().__init__()

        self.d_head = d_head
        self.n_generators = n_generators

        self.raw_generators = nn.Parameter(
            torch.randn(
                n_generators,
                d_head,
                d_head
            ) * 0.02
        )

        self.coeff_proj = nn.Linear(
            d_head,
            n_generators
        )

    def generators(self):
        matrix = self.raw_generators

        return (
            matrix
            - matrix.transpose(-1, -2)
        )

    def forward(self, x):

        coeffs = self.coeff_proj(x)

        generators = self.generators()

        return torch.einsum(
            "...g,gij->...ij",
            coeffs,
            generators
        )


def wilson_line_transport(
    a_i,
    a_j
):
    a_avg = 0.5 * (
        a_i + a_j
    )

    return torch.matrix_exp(
        -a_avg
    )


def yang_mills_plaquette_penalty(
    a_i,
    a_j
):
    f_comm = (
        a_i @ a_j
        - a_j @ a_i
    )

    return torch.einsum(
        "...ij,...ij->...",
        f_comm,
        f_comm
    )


class GeodesicGaugeAttention(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.n_heads = config.n_heads
        self.d_head = config.d_head

        self.manifold_rank = min(
            8,
            self.d_head
        )

        self.use_geodesic = config.use_geodesic
        self.use_gate = config.use_gate

        self.q_proj = nn.Linear(
            config.d_model,
            config.d_model
        )

        self.k_proj = nn.Linear(
            config.d_model,
            config.d_model
        )

        self.v_proj = nn.Linear(
            config.d_model,
            config.d_model
        )

        self.out_proj = nn.Linear(
            config.d_model,
            config.d_model
        )

        self.to_manifold_coords = nn.Linear(
            self.d_head,
            self.manifold_rank
        )

        self.metric_field = RiemannianMetricField(
            self.manifold_rank,
            metric_rank=self.manifold_rank,
            eps=config.metric_eps
        )

        self.gauge_conn = GaugeConnection(
            self.d_head,
            n_generators=config.gauge_group_dim
        )

        self.mix_logit = nn.Parameter(
            torch.full(
                (self.n_heads,),
                config.mix_init_bias
            )
        )

        self.dist_temperature = nn.Parameter(
            torch.ones(
                self.n_heads
            )
        )

        self.dropout = nn.Dropout(
            config.dropout
        )

        self.last_attention = None
        self.last_gate = None
        self.last_metric_sample = None

    def forward(
        self,
        x,
        causal_mask
    ):
        batch_size, seq_len, _ = x.shape

        heads = self.n_heads
        head_dim = self.d_head

        def split_heads(tensor):
            return tensor.view(
                batch_size,
                seq_len,
                heads,
                head_dim
            ).transpose(
                1,
                2
            )

        q = split_heads(
            self.q_proj(x)
        )

        k = split_heads(
            self.k_proj(x)
        )

        v = split_heads(
            self.v_proj(x)
        )

        dot_scores = torch.matmul(
            q,
            k.transpose(-2, -1)
        ) / math.sqrt(head_dim)

        if self.use_geodesic:

            xi = self.to_manifold_coords(q)
            xj = self.to_manifold_coords(k)

            g_i = self.metric_field(xi)
            g_j = self.metric_field(xj)

            self.last_metric_sample = (
                g_i.detach()
                [:1, :1, :1]
            )

            diff = (
                xi.unsqueeze(3)
                - xj.unsqueeze(2)
            )

            quad_i = torch.einsum(
                "bhijr,bhirs,bhijs->bhij",
                diff,
                g_i,
                diff
            )

            quad_j = torch.einsum(
                "bhijr,bhjrs,bhijs->bhij",
                diff,
                g_j,
                diff
            )

            quad = torch.clamp(
                0.5 * (
                    quad_i
                    + quad_j
                ),
                min=1e-8
            )

            geo_dist = torch.sqrt(
                quad
            )

            mix = torch.sigmoid(
                self.mix_logit
            ).view(
                1,
                heads,
                1,
                1
            )

            temperature = F.softplus(
                self.dist_temperature
            ).view(
                1,
                heads,
                1,
                1
            )

            combined_scores = (
                (1.0 - mix)
                * dot_scores
                - mix
                * temperature
                * geo_dist
            )

            self.last_gate = (
                torch.sigmoid(
                    self.mix_logit
                ).detach()
            )

        else:

            combined_scores = dot_scores

            self.last_gate = torch.zeros(
                heads,
                device=x.device
            )

            self.last_metric_sample = None

        combined_scores = combined_scores.masked_fill(
            ~causal_mask,
            float("-inf")
        )

        attention_weights = F.softmax(
            combined_scores,
            dim=-1
        )

        self.last_attention = (
            attention_weights.detach()
        )

        attention_weights = self.dropout(
            attention_weights
        )

        a_pos = self.gauge_conn(k)

        term_a = torch.matmul(
            attention_weights,
            v
        )

        if self.use_gate:

            term_b = torch.einsum(
                "bhipq,bhiq->bhip",
                a_pos,
                term_a
            )

            av = torch.einsum(
                "bhjpq,bhjq->bhjp",
                a_pos,
                v
            )

            term_c = torch.matmul(
                attention_weights,
                av
            )

            out = (
                term_a
                - 0.5 * term_b
                - 0.5 * term_c
            )

        else:

            out = term_a

        out = out.transpose(
            1,
            2
        ).reshape(
            batch_size,
            seq_len,
            heads * head_dim
        )

        out = self.out_proj(
            out
        )

        if seq_len > 1:

            a_shift = a_pos[
                :, :, 1:, :, :
            ]

            a_here = a_pos[
                :, :, :-1, :, :
            ]

            ym_penalty = (
                yang_mills_plaquette_penalty(
                    a_here,
                    a_shift
                ).mean()
            )

        else:

            ym_penalty = torch.zeros(
                (),
                device=x.device
            )

        return out, ym_penalty


class RicciCurvatureRegularizer(nn.Module):
    def __init__(
        self,
        d_model,
        probe_rank=4,
        n_probes=4
    ):
        super().__init__()

        self.probe_rank = probe_rank
        self.n_probes = n_probes

        self.to_probe_coords = nn.Linear(
            d_model,
            probe_rank
        )

        self.metric_field = RiemannianMetricField(
            probe_rank,
            metric_rank=probe_rank
        )

    def forward(
        self,
        pooled_hidden
    ):
        batch_size = pooled_hidden.shape[0]

        n = min(
            self.n_probes,
            batch_size
        )

        probe_idx = torch.randperm(
            batch_size,
            device=pooled_hidden.device
        )[:n]

        x_probe = self.to_probe_coords(
            pooled_hidden[probe_idx]
        )

        _, ricci_scalar = ricci_tensor_and_scalar(
            self.metric_field,
            x_probe
        )

        return (
            ricci_scalar ** 2
        ).mean()


class GGTBlock(nn.Module):
    def __init__(
        self,
        config
    ):
        super().__init__()

        self.ln1 = nn.LayerNorm(
            config.d_model
        )

        self.attn = GeodesicGaugeAttention(
            config
        )

        self.ln2 = nn.LayerNorm(
            config.d_model
        )

        self.ff = nn.Sequential(
            nn.Linear(
                config.d_model,
                config.d_ff
            ),
            nn.GELU(),
            nn.Dropout(
                config.dropout
            ),
            nn.Linear(
                config.d_ff,
                config.d_model
            ),
            nn.Dropout(
                config.dropout
            )
        )

    def forward(
        self,
        x,
        causal_mask
    ):
        attn_out, ym_penalty = self.attn(
            self.ln1(x),
            causal_mask
        )

        x = x + attn_out

        x = x + self.ff(
            self.ln2(x)
        )

        return x, ym_penalty


class GaugeGeometricTransformer(nn.Module):
    def __init__(
        self,
        config
    ):
        super().__init__()

        self.config = config

        self.tok_emb = nn.Embedding(
            config.vocab_size,
            config.d_model
        )

        self.pos_emb = nn.Embedding(
            config.max_seq_len,
            config.d_model
        )

        self.drop = nn.Dropout(
            config.dropout
        )

        self.blocks = nn.ModuleList(
            [
                GGTBlock(config)
                for _ in range(
                    config.n_layers
                )
            ]
        )

        self.ln_f = nn.LayerNorm(
            config.d_model
        )

        self.lm_head = nn.Linear(
            config.d_model,
            config.vocab_size,
            bias=False
        )

        self.curvature_reg = RicciCurvatureRegularizer(
            config.d_model
        )

        mask = torch.tril(
            torch.ones(
                config.max_seq_len,
                config.max_seq_len,
                dtype=torch.bool
            )
        )

        self.register_buffer(
            "causal_mask_full",
            mask,
            persistent=False
        )

    def forward(
        self,
        input_ids,
        targets=None,
        compute_curvature=True
    ):
        batch_size, seq_len = input_ids.shape

        if seq_len > self.config.max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds "
                f"max_seq_len {self.config.max_seq_len}"
            )

        positions = torch.arange(
            seq_len,
            device=input_ids.device
        ).unsqueeze(0)

        x = self.drop(
            self.tok_emb(input_ids)
            + self.pos_emb(positions)
        )

        causal_mask = self.causal_mask_full[
            :seq_len,
            :seq_len
        ]

        ym_penalties = []

        for block in self.blocks:

            x, ym_penalty = block(
                x,
                causal_mask
            )

            ym_penalties.append(
                ym_penalty
            )

        x = self.ln_f(x)

        logits = self.lm_head(x)

        if targets is None:
            return logits, None, {}

        ce_loss = F.cross_entropy(
            logits.reshape(
                -1,
                logits.size(-1)
            ),
            targets.reshape(-1)
        )

        ym_loss = torch.stack(
            ym_penalties
        ).mean()

        if (
            compute_curvature
            and self.config.curvature_reg_coeff > 0
        ):
            curvature_loss = self.curvature_reg(
                x.mean(dim=1)
            )
        else:
            curvature_loss = torch.zeros(
                (),
                device=x.device
            )

        total_loss = (
            ce_loss
            + self.config.yang_mills_coeff * ym_loss
            + self.config.curvature_reg_coeff * curvature_loss
        )

        loss_breakdown = {
            "ce_loss": ce_loss.item(),
            "yang_mills_loss": ym_loss.item(),
            "curvature_loss": curvature_loss.item(),
            "total_loss": total_loss.item(),
        }

        return (
            logits,
            total_loss,
            loss_breakdown
        )

    def gate_stats(self):

        gates = []

        for block in self.blocks:

            if block.attn.last_gate is not None:
                gates.append(
                    block.attn.last_gate
                )

        if not gates:
            return None

        values = torch.cat(
            [
                tensor.flatten()
                for tensor in gates
            ]
        )

        return {
            "gate_mean": values.mean().item(),
            "gate_std": (
                values.std().item()
                if values.numel() > 1
                else 0.0
            ),
            "gate_min": values.min().item(),
            "gate_max": values.max().item(),
        }

    def metric_condition_stats(self):

        for block in self.blocks:

            sample = (
                block.attn.last_metric_sample
            )

            if sample is not None:

                try:

                    eigvals = torch.linalg.eigvalsh(
                        sample.float()
                    )

                    minimum = eigvals.min().item()
                    maximum = eigvals.max().item()

                    condition = (
                        maximum
                        / max(
                            minimum,
                            1e-8
                        )
                    )

                    return {
                        "metric_min_eigenvalue": minimum,
                        "metric_max_eigenvalue": maximum,
                        "condition_number": condition,
                    }

                except Exception:

                    return None

        return None


GGT = GaugeGeometricTransformer


def build_gGT():
    return GGTConfig(
        vocab_size=4000,
        d_model=128,
        n_heads=4,
        n_layers=3,
        d_ff=512,
        max_seq_len=256,
        gauge_group_dim=8,
        dropout=0.0,
        flow_dt=0.05,
        yang_mills_coeff=0.0,
        curvature_reg_coeff=0.0,
        metric_eps=0.001,
        mix_init_bias=0.0,
        use_geodesic=True,
        use_gate=True,
    )


def load_gGT_checkpoint(
    checkpoint_path,
    device="cuda",
    strict=True
):
    device = torch.device(
        device
        if torch.cuda.is_available()
        else "cpu"
    )

    config = build_gGT()

    model = GGT(
        config
    ).to(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device
    )

    if not isinstance(
        checkpoint,
        dict
    ):
        raise ValueError(
            "Checkpoint must be a dictionary."
        )

    if "model" in checkpoint:
        state_dict = checkpoint["model"]
    elif "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(
        state_dict,
        strict=strict
    )

    model.eval()

    for parameter in model.parameters():
        parameter.requires_grad_(False)

    return (
        model,
        config,
        checkpoint
    )


@torch.no_grad()
def generate(
    model,
    input_ids,
    max_new_tokens=64,
    temperature=0.8,
    top_k=50
):
    model.eval()

    device = next(
        model.parameters()
    ).device

    input_ids = input_ids.to(
        device
    )

    for _ in range(
        max_new_tokens
    ):

        context = input_ids[
            :,
            -model.config.max_seq_len:
        ]

        logits, _, _ = model(
            context,
            targets=None
        )

        next_logits = logits[
            :, -1, :
        ]

        if temperature <= 0:
            next_token = torch.argmax(
                next_logits,
                dim=-1,
                keepdim=True
            )

        else:

            next_logits = (
                next_logits
                / temperature
            )

            if top_k is not None:

                k = min(
                    top_k,
                    next_logits.size(-1)
                )

                values, _ = torch.topk(
                    next_logits,
                    k
                )

                threshold = values[
                    :, -1
                ].unsqueeze(-1)

                next_logits = next_logits.masked_fill(
                    next_logits < threshold,
                    float("-inf")
                )

            probabilities = F.softmax(
                next_logits,
                dim=-1
            )

            next_token = torch.multinomial(
                probabilities,
                num_samples=1
            )

        input_ids = torch.cat(
            [
                input_ids,
                next_token
            ],
            dim=1
        )

    return input_ids
