"""Play a trained agent on hanab.live (see hanabirl/live/client.py for how to invite it)."""

import argparse
import logging
import os
from pathlib import Path

from hanabirl.live.client import LiveBot, load_dotenv
from hanabirl.policy import Policy


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, type=Path, help="run directory with config.json and checkpoint.msgpack")
    p.add_argument("--sample", action="store_true", help="sample moves instead of taking the most likely one")
    p.add_argument("--allow", nargs="*", help="only accept /join from these usernames")
    p.add_argument("--create-account", action="store_true", help="create the bot account on first login")
    p.add_argument("--host", default="hanab.live")
    p.add_argument("--insecure", action="store_true", help="http/ws instead of https/wss (local server)")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    load_dotenv(Path(__file__).parent / ".env")
    user, password = os.environ.get("HANABI_USERNAME"), os.environ.get("HANABI_PASSWORD")
    if not user or not password:
        raise SystemExit("set HANABI_USERNAME and HANABI_PASSWORD (environment or .env)")

    policy = Policy(args.run, greedy=not args.sample)
    logging.info("loaded %s (update %d)", args.run, policy.update)
    LiveBot(policy, args.host, user, password, secure=not args.insecure, create_account=args.create_account,
            allowed=set(args.allow) if args.allow else None).run()


if __name__ == "__main__":
    main()
