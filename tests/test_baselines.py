from auction_rl.baselines.first_price import FirstPriceAuction
from auction_rl.baselines.myerson_uniform import MyersonUniformAuction
from auction_rl.baselines.second_price import SecondPriceAuction
from auction_rl.core.spec import AuctionSpec
from auction_rl.core.types import AuctionState
from auction_rl.mechanism.encoding import nearest_payment_index


def test_first_price_winner_and_payment() -> None:
    spec = AuctionSpec(n_bidders=3, payment_bins=11)
    mechanism = FirstPriceAuction(spec)
    state = AuctionState(bids=[0.2, 0.7, 0.5])
    action = mechanism.act(state)
    assert action.allocation == 1
    assert action.payment_index == nearest_payment_index(0.7, spec)


def test_second_price_payment() -> None:
    spec = AuctionSpec(n_bidders=3, payment_bins=11)
    mechanism = SecondPriceAuction(spec)
    state = AuctionState(bids=[0.2, 0.7, 0.5])
    action = mechanism.act(state)
    assert action.allocation == 1
    assert action.payment_index == nearest_payment_index(0.5, spec)


def test_myerson_uniform_reserve_no_sale() -> None:
    spec = AuctionSpec(n_bidders=2, payment_bins=11, allow_no_sale=True)
    mechanism = MyersonUniformAuction(spec)
    state = AuctionState(bids=[0.4, 0.3])
    action = mechanism.act(state)
    assert action.allocation == spec.n_bidders


def test_myerson_uniform_payment() -> None:
    spec = AuctionSpec(n_bidders=2, payment_bins=11, allow_no_sale=True)
    mechanism = MyersonUniformAuction(spec)
    state = AuctionState(bids=[0.9, 0.6])
    action = mechanism.act(state)
    assert action.allocation == 0
    assert action.payment_index == nearest_payment_index(0.6, spec)
