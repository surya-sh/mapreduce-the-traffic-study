"""Outliving a dead `hadoop` client: find the YARN application it submitted and wait for it.

On the course's shared Dataproc master the `hadoop jar` client is often SIGKILLed (exit 9)
a few minutes in, while its job keeps running on YARN. Treating that as a failure and
resubmitting runs the same job twice into the same output folder. Instead: take the
application id from the client's output, wait for YARN to finish it, then look at the output.
"""

import re
import subprocess
import time

APP = re.compile(r"application_\d+_\d+")
DONE = {"FINISHED", "FAILED", "KILLED"}


def applications(text: str) -> list[str]:
    """Application ids in a client's output, in order of first mention."""
    return list(dict.fromkeys(APP.findall(text)))


def status(app: str) -> tuple[str, str] | None:
    """(state, final state) of an application, or None if YARN could not be asked."""
    p = subprocess.run(
        ["yarn", "application", "-status", app], capture_output=True, text=True
    )
    if p.returncode != 0:
        return None
    fields = dict(
        (k.strip(), v.strip())
        for k, _, v in (line.partition(" : ") for line in p.stdout.splitlines())
        if v
    )
    if "State" not in fields:
        return None
    return fields["State"], fields.get("Final-State", "")


def wait(app: str, poll: float = 30.0, give_up: int = 20) -> str:
    """Wait until YARN is done with `app`; returns its final state ("UNKNOWN" if YARN
    could not be asked `give_up` times in a row)."""
    misses = 0
    while True:
        s = status(app)
        if s is None:
            misses += 1
            if misses >= give_up:
                return "UNKNOWN"
        else:
            misses = 0
            state, final = s
            if state in DONE:
                return final or state
        time.sleep(poll)


def wait_all(text: str, poll: float = 30.0) -> dict[str, str]:
    """Wait for every application a client's output mentions; their final states."""
    return {app: wait(app, poll) for app in applications(text)}
