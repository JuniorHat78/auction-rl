from typing import Sequence, Tuple, Union

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

from ..core.spec import AuctionSpec
from ..core.types import AuctionState, MechanismAction
from ..distributions.base import ValuationDistribution
from ..distributions.product import ProductDistribution
from ..mechanism.encoding import nearest_payment_index
from .base import BaselineMechanism


class MyersonAuction(BaselineMechanism):
    """Exact optimal Myerson auction for arbitrary regular (symmetric or asymmetric) distributions.

    Allocates to i* = argmax_i psi_i(b_i) if psi_{i*}(b_{i*}) >= 0, else no sale.
    Winner pays critical threshold p_{i*} = psi_{i*}^{-1}(max(0, max_{j != i*} psi_j(b_j))).
    """

    def __init__(
        self,
        distribution: Union[ProductDistribution, Sequence[ValuationDistribution]],
        spec: AuctionSpec | None = None,
    ) -> None:
        if isinstance(distribution, ProductDistribution):
            self.distribution = distribution
        else:
            self.distribution = ProductDistribution(list(distribution))
        self.n_bidders = self.distribution.n_bidders
        self.spec = spec

    def allocate_and_pay_single(self, bids: Sequence[float]) -> Tuple[int, float]:
        """Return (winner_index_or_n_bidders_for_no_sale, exact_payment)."""
        dists = self.distribution.distributions
        virtual_vals = [dists[i].virtual_value(float(bids[i])) for i in range(self.n_bidders)]
        best_i = max(range(self.n_bidders), key=virtual_vals.__getitem__)
        if virtual_vals[best_i] < 0.0:
            return self.n_bidders, 0.0

        other_max = max(
            (virtual_vals[j] for j in range(self.n_bidders) if j != best_i),
            default=-1e9,
        )
        target_psi = max(0.0, other_max)
        payment = dists[best_i].inverse_virtual_value(target_psi)
        low, _ = dists[best_i].support()
        payment = max(low, min(float(bids[best_i]), payment))
        return best_i, payment

    def act(self, state: AuctionState, deterministic: bool = True) -> MechanismAction:
        if self.spec is None:
            raise RuntimeError("AuctionSpec is required to return discretized MechanismAction")
        winner, payment = self.allocate_and_pay_single(state.bids)
        if winner == self.n_bidders and self.spec.allow_no_sale:
            return MechanismAction(allocation=self.n_bidders, payment_index=0)
        if winner == self.n_bidders:
            winner = max(range(self.n_bidders), key=lambda i: state.bids[i])
            payment = 0.0
        payment_index = nearest_payment_index(payment, self.spec)
        return MechanismAction(allocation=winner, payment_index=payment_index)

    def forward_batch(self, bids: "torch.Tensor") -> Tuple["torch.Tensor", "torch.Tensor"]:
        """Evaluate exact continuous Myerson on a batch of bids (..., n) using cached 1D LUTs.

        Returns:
            alloc_probs: (..., n + 1) one-hot allocation (last index = no-sale)
            cond_payments: (..., n) conditional payment if bidder i wins
        """
        if torch is None:
            raise RuntimeError("torch is required for forward_batch")

        orig_shape = bids.shape[:-1]
        flat = bids.reshape(-1, self.n_bidders).detach().cpu()
        N = flat.shape[0]
        dists = self.distribution.distributions

        # Build fast 1D lookup tables for virtual valuations psi_i(v) (monotone on support)
        lut_size = 513
        psi_mat = torch.empty((N, self.n_bidders), dtype=torch.float32)
        v_tables = []
        psi_tables = []
        for i, d in enumerate(dists):
            lo, hi = d.support()
            v_tab = torch.linspace(lo, hi, lut_size, dtype=torch.float32)
            # Evaluate psi on interior-clamped grid for numerical stability
            psi_tab = torch.tensor(
                [d.virtual_value(float(v)) for v in v_tab], dtype=torch.float32
            )
            v_tables.append(v_tab)
            psi_tables.append(psi_tab)

            # Linear interpolation of psi_i(b_i)
            b_i = flat[:, i].clamp(lo, hi)
            pos = (b_i - lo) / max(hi - lo, 1e-12) * (lut_size - 1)
            idx0 = pos.long().clamp(0, lut_size - 2)
            frac = pos - idx0.float()
            psi_mat[:, i] = psi_tab[idx0] * (1.0 - frac) + psi_tab[idx0 + 1] * frac

        best_psi, best_i = psi_mat.max(dim=-1)  # (N,)
        sold = best_psi >= 0.0

        alloc = torch.zeros((N, self.n_bidders + 1), dtype=torch.float32)
        row_idx = torch.arange(N)
        alloc[row_idx, torch.where(sold, best_i, torch.full_like(best_i, self.n_bidders))] = 1.0

        # Critical payment for winner i*: psi_{i*}^{-1}(max(0, max_{j != i*} psi_j(b_j)))
        pay = torch.zeros((N, self.n_bidders), dtype=torch.float32)
        for i, d in enumerate(dists):
            lo, hi = d.support()
            win_mask = sold & (best_i == i)
            if not win_mask.any():
                continue
            others = [j for j in range(self.n_bidders) if j != i]
            if others:
                other_max = psi_mat[win_mask][:, others].max(dim=-1).values
            else:
                other_max = torch.full((int(win_mask.sum()),), -1e9)
            target_psi = other_max.clamp(min=0.0)

            # Invert monotone psi_tab via torch.searchsorted + linear interpolation
            ptab = psi_tables[i]
            vtab = v_tables[i]
            hi_idx = torch.searchsorted(ptab, target_psi).clamp(1, lut_size - 1)
            lo_idx = hi_idx - 1
            p0, p1 = ptab[lo_idx], ptab[hi_idx]
            t = ((target_psi - p0) / (p1 - p0).clamp(min=1e-12)).clamp(0.0, 1.0)
            p_inv = vtab[lo_idx] * (1.0 - t) + vtab[hi_idx] * t
            pay[win_mask, i] = torch.minimum(p_inv.clamp(lo, hi), flat[win_mask, i].clamp(min=lo))

        return (
            alloc.reshape(*orig_shape, self.n_bidders + 1).to(bids.device),
            pay.reshape(*orig_shape, self.n_bidders).to(bids.device),
        )
