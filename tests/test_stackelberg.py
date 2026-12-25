import math
import torch

from auction_rl.baselines.batched import FirstPriceBatched, SecondPriceBatched
from auction_rl.baselines.myerson import MyersonAuction
from auction_rl.bidders.best_response import BestResponseBidder
from auction_rl.distributions import BetaDistribution, ProductDistribution, UniformDistribution
from auction_rl.env.stackelberg_env import StackelbergAuctionEnv
from auction_rl.policies.continuous_mechanism import ContinuousMechanismPolicy


def test_beta_cdf_and_myerson_reserve() -> None:
    d = BetaDistribution(2.0, 2.0)
    # Exact Beta(2, 2) CDF is 3v^2 - 2v^3
    for v in (0.1, 0.25, 0.5, 0.75, 0.9):
        expected = 3 * v**2 - 2 * v**3
        assert abs(d.cdf(v) - expected) < 1e-10
    # Exact reserve where psi(v)=0 solves 8v^2 - v - 1 = 0 -> (1 + sqrt(33)) / 16
    expected_reserve = (1.0 + math.sqrt(33.0)) / 16.0
    assert abs(d.reserve_price() - expected_reserve) < 1e-6


def test_asymmetric_myerson_handicaps_stronger_bidder() -> None:
    dist = ProductDistribution([UniformDistribution(0.0, 1.0), UniformDistribution(0.0, 2.0)])
    myerson = MyersonAuction(dist)
    # psi_0(0.8) = 0.6 > psi_1(1.2) = 0.4 -> bidder 0 wins despite lower bid!
    winner, payment = myerson.allocate_and_pay_single([0.8, 1.2])
    assert winner == 0
    assert abs(payment - 0.7) < 1e-6

    # Below both reserves (0.5 and 1.0) -> no sale
    winner, payment = myerson.allocate_and_pay_single([0.4, 0.9])
    assert winner == 2
    assert payment == 0.0


def test_revenue_equivalence_and_myerson_in_stackelberg_env() -> None:
    dist = ProductDistribution([UniformDistribution(0.0, 1.0), UniformDistribution(0.0, 1.0)])
    env = StackelbergAuctionEnv(dist, val_grid_size=30, bid_grid_size=31, eval_ibr_iters=60)

    fp_bne, _ = env.evaluate_mechanism(FirstPriceBatched(2), run_hedge=False)
    sp_bne, _ = env.evaluate_mechanism(SecondPriceBatched(2), run_hedge=False)
    my_bne, _ = env.evaluate_mechanism(MyersonAuction(dist), run_hedge=False)

    # Revenue equivalence: FP BNE ~= SP BNE ~= 1/3
    assert abs(float(fp_bne.revenue) - 1.0 / 3.0) < 0.015
    assert abs(float(sp_bne.revenue) - 1.0 / 3.0) < 0.015
    assert float(fp_bne.exploitability) < 0.005
    # Myerson ~= 5/12 = 0.4167 with ~0.25 no-sale rate and zero ex-post IR violation
    assert abs(float(my_bne.revenue) - 5.0 / 12.0) < 0.015
    assert abs(float(my_bne.no_sale_rate) - 0.25) < 0.03
    assert float(my_bne.ex_post_ir_violation) == 0.0
    assert abs(env.exact_myerson_revenue() - 5.0 / 12.0) < 0.002


def test_continuous_policy_batched_matches_single_forward() -> None:
    torch.manual_seed(0)
    policy = ContinuousMechanismPolicy(n_bidders=2, hidden_dim=16, scales=[1.0, 2.0])
    bids = torch.tensor([[0.3, 0.9], [0.8, 1.7], [0.0, 0.5]], dtype=torch.float32)

    alloc_single, pay_single = policy.forward_batch(bids)
    flat = policy.get_flat_params().unsqueeze(0).repeat(3, 1)
    alloc_batch, pay_batch = policy.forward_param_batch(flat, bids)

    assert torch.allclose(alloc_single, alloc_batch[0], atol=1e-6)
    assert torch.allclose(pay_single, pay_batch[0], atol=1e-6)
    # Ex-post IR: 0 <= p_i <= b_i
    assert (pay_single >= -1e-6).all()
    assert (pay_single <= bids + 1e-6).all()


def test_best_response_bidder_interpolation() -> None:
    bidder = BestResponseBidder([0.0, 0.5, 1.0], [0.0, 0.25, 0.5])
    assert abs(bidder.bid(0.25) - 0.125) < 1e-9
    assert abs(bidder.bid(0.75) - 0.375) < 1e-9
