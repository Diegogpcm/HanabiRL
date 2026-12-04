"""Off-belief learning (OBL, Hu et al. 2021), level 1: fictitious states for the acting player.

OBL trains a policy whose moves are evaluated as if the partner's past moves had come from a fixed policy pi_0.
At level 1, pi_0 plays at random, so the past carries no conventions: the actor's belief about its own hand is just
what is public (clue knowledge and card counting). The learning target for a move is computed in a fictitious state
where the actor's hand is redrawn from that belief (and the undealt deck reshuffled from the remaining cards), the
partner then answers with the current policy, and the value is read at the actor's next turn.

`resample_hand(env, key, state)` returns that fictitious state for the current player. The draw is exact: slots are
sampled independently from (clue knowledge x unseen count) and accepted with probability
prod_card count!/(count-k)! / count^k, which turns the independent product into the uniform distribution over the
remaining physical cards. After `tries` rejections it keeps the true hand (always consistent); the returned flag
says whether a sample was accepted.

Note: under a random pi_0 the partner's choice of clue is not exactly uninformative (the set of legal clues depends
on our hand); like the paper, this is ignored.
"""

import jax
import jax.numpy as jnp


def unseen_counts(env, state, seat):
    """Cards [C*R] that `seat` cannot see: its own hand plus the undealt deck."""
    full = env.get_full_deck().sum(0).ravel()
    others = state.player_hands.sum(1).reshape(env.num_agents, -1)  # [N, C*R]
    seen = others.sum(0) - others[seat]
    return full - state.discard_pile.sum(0).ravel() - state.fireworks.ravel() - seen


def resample_hand(env, key, state, tries: int = 32):
    """Returns (fictitious state, accepted) with the current player's hand redrawn from public knowledge."""
    hs, ncards = env.hand_size, env.num_colors * env.num_ranks
    seat = jnp.argmax(state.cur_player_idx)
    hand = state.player_hands[seat].reshape(hs, ncards)
    occupied = hand.any(-1)
    count = unseen_counts(env, state, seat)
    weights = state.card_knowledge[seat].reshape(hs, ncards) * count  # [hs, C*R]

    k_draw, k_acc, k_deck = jax.random.split(key, 3)
    logits = jnp.where(weights > 0, jnp.log(jnp.maximum(weights, 1e-30)), -jnp.inf)
    draws = jax.random.categorical(k_draw, logits, axis=-1, shape=(tries, hs))  # [tries, hs]
    onehot = jax.nn.one_hot(draws, ncards) * occupied[None, :, None]
    k = onehot.sum(1)  # [tries, C*R] copies of each card in the drawn hand
    # count!/(count-k)! / count^k, as a product over the k copies
    j = jnp.arange(hs)
    ratio = jnp.where(j[None, None, :] < k[..., None], (count[None, :, None] - j) / jnp.maximum(count, 1)[None, :, None], 1.0)
    accept_p = jnp.prod(ratio, axis=(1, 2))
    accepted = jax.random.uniform(k_acc, (tries,)) < accept_p
    first = jnp.argmax(accepted)
    ok = accepted.any()
    new_hand = jnp.where(ok, onehot[first], hand)  # [hs, C*R]

    return set_hand(env, k_deck, state, seat, new_hand), ok


def set_hand(env, key, state, seat, new_hand):
    """`state` with `seat`'s hand replaced by new_hand [hs, C*R] (one-hot rows, zero rows for empty slots) and the
    undealt deck rebuilt as a random shuffle of the cards `seat` cannot see that are not in new_hand."""
    ncards = env.num_colors * env.num_ranks
    count = unseen_counts(env, state, seat)
    pool = (count - new_hand.sum(0)).astype(jnp.int32)
    cards = jnp.repeat(jnp.arange(ncards), pool, total_repeat_length=env.deck_size)
    n_left = pool.sum()
    order = jnp.argsort(jnp.where(jnp.arange(env.deck_size) < n_left,
                                  jax.random.uniform(key, (env.deck_size,)), 2.0))
    cards = cards[order]
    pos = jnp.arange(env.deck_size) - state.num_cards_dealt
    undealt = (pos >= 0) & (pos < n_left)
    deck = jax.nn.one_hot(cards[jnp.clip(pos, 0, env.deck_size - 1)], ncards) * undealt[:, None]
    deck = deck.reshape(state.deck.shape).astype(state.deck.dtype)
    hands = state.player_hands.at[seat].set(new_hand.reshape(state.player_hands.shape[1:]).astype(state.player_hands.dtype))
    return state.replace(player_hands=hands, deck=deck)
