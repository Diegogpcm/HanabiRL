"""Replay a hanab.live game in JaxMARL and compare a policy's choices with the moves made.

    python replay_game.py <game id> --run outputs/<run> --seat <0|1>

The game id is on the site's history pages (or https://hanab.live/api/v1/history/<user>).
"""

import argparse

from hanabirl.live.client import describe
from hanabirl.live.mirror import GameMirror
from hanabirl.live.replay import fetch_game, replay
from hanabirl.policy import Policy


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("game_id", type=int)
    p.add_argument("--run", help="policy to compare against (run directory)")
    p.add_argument("--seat", type=int, default=0, help="the seat the policy played")
    args = p.parse_args()

    game = fetch_game(args.game_id)
    policy = Policy(args.run) if args.run else None
    names = game["playerNames"]
    labels = GameMirror(len(names), args.seat)  # only used to name actions
    mismatches = 0
    for t in replay(game, policy, args.seat):
        if t.get("final"):
            print(f"\nfinal: score {t['score']}/25 (fireworks {t['fireworks']}, lives left {t['lives']})")
            break
        line = f"{t['turn']:3d} {names[t['player']]:>10}: {t['text']:<45} hand {' | '.join(t['hand'])}"
        if policy is not None and t["player"] == args.seat:
            probs = t["probs"]
            choice = int(probs.argmax())
            top = sorted(range(len(probs)), key=lambda a: -probs[a])[:3]
            alts = ", ".join(f"{describe(labels, a)} {probs[a]:.2f}" for a in top if probs[a] > 0.005)
            same = choice == t["action"]
            mismatches += not same
            line += f"\n{'':15}policy: {alts}" + ("" if same else "   <-- DIFFERENT from the move made")
        print(line)
    if policy is not None:
        print(f"policy choice differed from the move made at {mismatches} of {names[args.seat]}'s turns")


if __name__ == "__main__":
    main()
