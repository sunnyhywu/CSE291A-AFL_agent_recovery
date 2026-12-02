"""World drift: another actor changes the world between the faulty run and its recovery.

Every Phase 2 recovery so far assumed the agent was the only actor, so the recording stayed a
true picture of the world and a reset was harmless. Here another actor changes one thing while
the agents are not looking, after the faulty run and before recovery:

* `relevant`: an object of a type the task names is moved to another receptacle;
* `container`: a receptacle that can be opened is opened or closed;
* `irrelevant`: an object the task never names is moved (the control: nothing the agents need
  changed).

ALFWorld has one body, so the other actor borrows it and returns it: it walks over, makes the
change and walks back, putting down and picking up again whatever the agent was holding. The
agents never see these commands. A planned drift is checked against the simulator's world
facts (`AlfworldEnvironment(facts=True)`): its net effect must be exactly the intended change.
"""
from dataclasses import dataclass, field
import random
import re

from .policy import goal_words

KINDS = ('relevant', 'container', 'irrelevant')
_FACT = re.compile(r'^(\w+)\((.*)\)$')


def parse(fact: str) -> tuple[str, list[str]]:
    """'inreceptacle(apple 1: object, countertop 1: receptacle)' -> ('inreceptacle',
    ['apple 1', 'countertop 1'])."""
    match = _FACT.match(fact)
    if not match:
        return fact, []
    return match.group(1), [part.split(':')[0].strip() for part in match.group(2).split(',')]


def state(facts) -> set[str]:
    """The facts that hold (the simulator also reports negated ones after an action)."""
    return {f for f in facts if not f.startswith('not_')}


@dataclass
class World:
    """What the drift actor needs to know about the world, from its facts."""
    location: dict[str, str] = field(default_factory=dict)   # object -> receptacle
    held: str | None = None
    opened: set[str] = field(default_factory=set)
    openable: set[str] = field(default_factory=set)
    otype: dict[str, str] = field(default_factory=dict)      # object -> type word ('apple')
    rtype: dict[str, str] = field(default_factory=dict)      # receptacle -> type word
    contains: set[tuple[str, str]] = field(default_factory=set)  # (rtype, otype) allowed
    pickupable: set[str] = field(default_factory=set)

    @classmethod
    def of(cls, facts) -> 'World':
        world = cls()
        for fact in state(facts):
            name, args = parse(fact)
            if name == 'inreceptacle':
                world.location[args[0]] = args[1]
            elif name == 'holds':
                world.held = args[1]
            elif name == 'opened':
                world.opened.add(args[0])
            elif name == 'openable':
                world.openable.add(args[0])
            elif name == 'objecttype':
                world.otype[args[0]] = args[1].removesuffix('type')
            elif name == 'receptacletype':
                world.rtype[args[0]] = args[1].removesuffix('type')
            elif name == 'cancontain':
                world.contains.add((args[0].removesuffix('type'), args[1].removesuffix('type')))
            elif name == 'pickupable':
                world.pickupable.add(args[0])
        return world

    def accessible(self, receptacle: str) -> bool:
        return receptacle not in self.openable or receptacle in self.opened


@dataclass
class Drift:
    kind: str
    commands: list[str]
    entity: str        # the object moved or the receptacle opened or closed
    change: str        # human-readable intended change
    added: set[str]    # facts the change adds (checked against the world afterwards)
    removed: set[str]


def _stash(world: World, here: str, words: set[str], avoid: set[str]) -> str | None:
    """Where the borrowed body can put down what the agent holds: a receptacle the task does
    not name (putting it there must not complete the task) that can hold it."""
    def fits(r):
        return (r not in avoid and world.accessible(r) and world.rtype.get(r) not in words
                and (world.rtype.get(r), world.otype.get(world.held)) in world.contains)
    if fits(here):
        return here
    return next((r for r in sorted(world.rtype) if fits(r)), None)


def _move_script(world: World, here: str, obj: str, source: str, target: str,
                 stash: str | None) -> list[str]:
    commands, at = [], here

    def go(place):
        nonlocal at
        if place != at:
            commands.append(f'go to {place}')
            at = place
    if world.held:
        go(stash)
        commands.append(f'move {world.held} to {stash}')
    go(source)
    opened = source in world.openable and source not in world.opened
    if opened:
        commands.append(f'open {source}')
    commands.append(f'take {obj} from {source}')
    if opened:
        commands.append(f'close {source}')
    go(target)
    commands.append(f'move {obj} to {target}')
    if world.held:
        go(stash)
        commands.append(f'take {world.held} from {stash}')
    go(here)
    return commands


def candidates(facts, kind: str, goal: str, here: str | None, used: set[str],
               rng: random.Random) -> list[Drift]:
    """Drifts of `kind` that could be made from this world, most relevant first. `here` is the
    receptacle the agent stands at (None in the middle of the room, where the borrowed body
    could not be returned), `used` the objects and receptacles the recorded run acted on."""
    if here is None or kind not in KINDS:
        return []
    world, words = World.of(facts), goal_words(goal)
    if kind == 'container':
        # Receptacles the task names or that hold an object it names, then the others.
        named = [r for r in sorted(world.openable) if world.rtype.get(r) in words
                 or any(world.location.get(o) == r and world.otype.get(o) in words
                        for o in world.location)]
        others = sorted(world.openable - set(named))
        rng.shuffle(others)
        drifts = []
        for receptacle in named + others:
            closing = receptacle in world.opened
            verb = 'close' if closing else 'open'
            commands = ([f'go to {receptacle}'] if receptacle != here else [])
            commands += [f'{verb} {receptacle}'] + ([f'go to {here}'] if receptacle != here else [])
            fact = next((f for f in state(facts) if f.startswith('openable(')
                         and parse(f)[1][0] == receptacle), None)
            opened_fact = fact.replace('openable(', 'opened(', 1) if fact else f'opened({receptacle})'
            drifts.append(Drift(kind, commands, receptacle,
                                f'{"closed" if closing else "opened"} {receptacle}',
                                set() if closing else {opened_fact},
                                {opened_fact} if closing else set()))
        return drifts
    relevant = kind == 'relevant'
    objects = [o for o in sorted(world.location) if o in world.pickupable and o != world.held
               and (world.otype.get(o) in words) == relevant]
    # Prefer objects the recorded run touched (the agents relied on where they were).
    objects.sort(key=lambda o: (o not in used, rng.random()))
    drifts = []
    for obj in objects:
        source = world.location[obj]
        targets = [r for r in sorted(world.rtype) if r != source and world.accessible(r)
                   and (world.rtype[r], world.otype.get(obj)) in world.contains
                   # Never complete the task for the agents (a target the goal names).
                   and world.rtype[r] not in words]
        rng.shuffle(targets)
        for target in targets[:3]:
            stash = _stash(world, here, words, set()) if world.held else None
            if world.held and stash is None:
                continue
            drifts.append(Drift(kind, _move_script(world, here, obj, source, target, stash), obj,
                                f'moved {obj} from {source} to {target}', set(), set()))
    return drifts


def net_change(before, after) -> tuple[set[str], set[str]]:
    """Facts added and removed between two world states, ignoring the agent's position, which
    a drift returns to where it was, and which places it has looked at ('checked', which a
    'look' adds)."""
    keep = lambda f: not f.startswith(('atlocation(', 'checked(', 'not_'))  # noqa: E731
    b, a = {f for f in before if keep(f)}, {f for f in after if keep(f)}
    return a - b, b - a


def acceptable(drift: Drift, added: set[str], removed: set[str]) -> bool:
    """The drift changed exactly what it meant to: one object's place, or one receptacle's
    open state, and nothing else (the agent holds what it held and stands where it stood)."""
    touched = {parse(f)[1][0] for f in added | removed if parse(f)[1]}
    names = {parse(f)[0] for f in added | removed}
    if drift.kind == 'container':
        return touched == {drift.entity} and names == {'opened'}
    return (touched == {drift.entity} and names <= {'inreceptacle', 'objectatlocation'}
            and bool(added) and bool(removed))


def persists(drift: Drift, facts) -> bool:
    """Whether the world still shows the drift's change."""
    now = state(facts)
    return drift.added <= now and not (drift.removed & now)
