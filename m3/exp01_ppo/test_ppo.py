from types import SimpleNamespace
import math
import pytest
import torch
from ppo import ActorCritic, MultiDismantler, PPO, gae, objective, rollout


def test_gae():
    valid = torch.tensor([[True, True], [True, False], [True, False]])
    reward = torch.tensor([[1., 3.], [2., 0.], [4., 0.]])
    value = torch.tensor([[2., 1.], [1., 99.], [2., 77.]])
    adv, ret = gae(reward, value, valid, 1., 1.)
    torch.testing.assert_close(ret, torch.tensor([[7., 3.], [6., 0.], [4., 0.]]))
    adv, ret = gae(reward, value, valid, .5, .5)
    torch.testing.assert_close(adv, torch.tensor([[.125, 2.], [2.5, 0.], [2., 0.]]))


def test_clipping_and_mask():
    # Ratios of 1.5 and 0.5 for positive/negative advantages respectively.
    logits = torch.tensor([[math.log(3), 0., -torch.inf], [0., math.log(3), -torch.inf]],
                          requires_grad=True)
    loss, entropy, kl, clipped = objective(logits, torch.tensor([0, 0]),
                                          torch.full((2,), math.log(.5)), torch.tensor([1., -1.]), .2)
    assert loss.item() == pytest.approx(-.2, abs=1.e-6)
    assert clipped == 1 and kl > 0
    assert entropy.item() == pytest.approx(-.75*math.log(.75)-.25*math.log(.25))
    (loss - .01 * entropy).backward()
    assert torch.isfinite(logits.grad).all() and logits.grad[:, 2].eq(0).all()


@pytest.mark.parametrize("cost", ["unit", "degree"])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU training")
def test_unchanged_actor_and_on_policy_data(cost):
    a = SimpleNamespace(cost=cost, envs=64, gamma=1., lam=.95, eager=False,
                        lr=.0003, max_grad_norm=.5, clip=.2, vf=.5, entropy=.01)
    with torch.cuda.stream(torch.cuda.Stream()):
        torch.manual_seed(2026)
        net = ActorCritic(32).cuda()
        torch.manual_seed(2026)
        original = MultiDismantler(32).cuda()
        d = rollout(net, a)
        assert not any(x.requires_grad for x in d.values())
        logits = original(d["edges"], d["info"], d.get("weight"))
        lp = logits.log_softmax(1).gather(1, d["action"][:, None]).flatten()
        assert torch.isfinite(lp).all()
        torch.testing.assert_close(lp, d["old_logp"], atol=1e-5, rtol=1e-5)
        eager = ActorCritic(32).cuda()
        eager.load_state_dict(net.state_dict())
        learner = PPO(net, a)
        control = PPO(eager, SimpleNamespace(**{**vars(a), "eager": True}))
        for i in range(6):
            idx = torch.arange(64, device="cuda") + i*64
            learner.step(d, idx)
            control.step(d, idx)
        for p, q in zip(net.parameters(), eager.parameters()):
            torch.testing.assert_close(p, q, atol=1e-6, rtol=1e-5)
        assert not torch.equal(net.actor.readout.weight, original.readout.weight)
        assert torch.isfinite(learner.stats).all()
