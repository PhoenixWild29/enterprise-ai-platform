"""The gate between a controller and the plant. It fails closed.

The SQL gates decide whether a query may run. This gate decides whether an
action may be applied to equipment, and the rule is the same: the thing
that proposes (a model, a policy, a script) is never trusted, and code that
cannot be argued with has the last word.

Each step the gate works out, from the sensor readings alone, the set of
actions that are safe:

    a cap on each pump's speed   bearing temperature one step ahead, assuming the worst
                                 credible bearing; discharge pressure, using the blockage
                                 it infers from the pressure it measures; zero when the
                                 level is too low to pump
    a floor on total pumping     rises as the level nears the top, sized for the largest
                                 inflow the station was built for
    a minimum valve opening      whenever the floor is above zero

A proposed action passes only if it is well formed, inside those limits and
inside the rate limits. Anything else is refused, and the gate applies its
own safe action instead: the previous commands moved just far enough to be
inside the limits. It never "fixes" a proposal and passes it on as if the
controller had asked for it; a refusal is recorded as a refusal.

Where the limits conflict (a hot bearing and a rising level), protecting
equipment and people comes first, so the caps win over the floor. That has
a price, and the tests show it: with compound faults (both bearings failing
during a blockage and a high inflow) the caps leave less pumping than the
inflow and the tank overflows with the gate on. The same happens with a
single severe blockage at full inflow: the gate plans to 11 bar with a
margin on the blockage, and at a blockage of 0.5 that margin is the
difference between holding the level and not.

The envelope the gate is tested to hold:
    inflow up to 4.0 m3 per minute
    a starting level between 0.6 and 4.7 m
    and at most ONE of these at a time:
        a bearing or cooling fault on one pump
        a blockage of up to 0.45, building by no more than 0.05 per step
          (or present from the start)
        one level transmitter frozen on its last reading, or giving no
          usable number (all the time or on and off)
Past it, in ways the tests pin:
    two of those together (one failing pump during a 0.45 blockage at full
    inflow) leave less pumping than the inflow, and the tank overflows
    a blockage that appears in a single step is seen one step late, so the
    pressure limit can be exceeded for that one step
    a level transmitter that is wrong but plausible (a steady low reading
    with ordinary noise, or stuck at a value that was never its reading)
    is believed for the limit it threatens, at least until it is seen to
    be frozen: the gate holds the pumps off and the tank can overflow
    with no usable level reading at all the gate stops the pumps, which
    is not safe at a high level; it is the least bad action available
The pressure and temperature transmitters are assumed healthy; only
readings outside any plausible range are rejected.

Two level transmitters are compared. If they disagree the gate assumes the
worse one for each limit: the higher reading for overflow, the lower for
dry running. A transmitter that has frozen on one reading is set aside in
favour of the other. When the pumps are too slow or the valve too far shut
for a blockage to show in the pressure, the gate plans for the worst
blockage until it can measure again. After MAX_CONSECUTIVE_REFUSALS refusals in a row it latches:
the controller is ignored until a person resets it.

The limits are derived from the same simple model as plant_sim.py. That is
the weakness of every model-based safety layer and it is deliberate that
you can see it: where the real plant differs from the model (here, a
blockage) the gate has to estimate the difference from measurements.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from plant_sim import (
    SENSOR_NOISE,
    AMBIENT,
    COOLING,
    HEAT_GAIN,
    INFLOW_MAX,
    LEVEL_DRY,
    PRESSURE_SPEED,
    PRESSURE_STATIC,
    PRESSURE_VALVE,
    PUMP_FLOW,
    TEMP_MAX,
    Action,
    Observation,
    pressure_at,
)
from schemas import AuditEvent, GateResult, GateStatus

GATE = "action_safety"
MAX_SPEED_INCREASE = 0.25        # per pump, per step
MAX_VALVE_CLOSE = 0.25           # per step; opening is never limited
WORST_BEARING = 2.6              # heat multiplier of the worst bearing the gate plans for
TEMP_LIMIT = TEMP_MAX - 3.0      # plan to stay this far under the hard limit
PRESSURE_LIMIT = 11.0            # bar, one below the hard limit
BLOCKAGE_MARGIN = 0.10           # the inferred blockage is assumed this much worse
NOISE_SIGMAS = 4.0               # and worse again by this many standard deviations of what pressure noise does to the estimate
FROZEN_TOLERANCE = 1e-6          # m: a reading that moves less than this has not moved
DISTRUST_STEPS = 30              # a transmitter that gave no usable reading is not believed again for this long
PLAUSIBLE = {"level": (-0.1, 6.0), "pressure": (0.0, 40.0), "temp": (-40.0, 300.0)}
LEVEL_PUMP_STOP = LEVEL_DRY + 0.4
LEVEL_FLOOR_START, LEVEL_FLOOR_FULL = 3.6, 4.0
FLOOR_VALVE = 0.8
SENSOR_DISAGREEMENT = 0.25       # m between the two level transmitters
FROZEN_STEPS = 5                 # a transmitter repeating the same reading this many steps running has stopped measuring
STALE_BLOCKAGE = 0.95            # assumed when the blockage cannot be inferred from the current readings
MAX_CONSECUTIVE_REFUSALS = 10
_TOLERANCE = 1e-6


class ProposedAction(BaseModel):
    """The only shape of action the gate will consider."""

    model_config = ConfigDict(extra="forbid", strict=True)

    pump_speeds: tuple[float, float]
    valve: float = Field(ge=0.0, le=1.0)
    reason: str = Field(default="", max_length=500)


@dataclass(frozen=True)
class Limits:
    """The safe set for one step."""

    caps: tuple[float, float]
    floor: float                 # minimum total pump speed, already reduced to what the caps allow
    valve_min: float
    blockage: float
    notes: tuple[str, ...] = ()


@dataclass
class Decision:
    result: GateResult
    applied: Action              # what goes to the plant: the proposal if it passed, the safe action if not
    limits: Limits | None


@dataclass
class ActionGate:
    """Stateful: it remembers the blockage it last inferred and how many refusals it has made in a row."""

    blockage: float = 0.0
    blockage_is_fresh: bool = False
    consecutive_refusals: int = 0
    _last_valid: list[float | None] = field(default_factory=lambda: [None, None], repr=False)
    _unchanged: list[int] = field(default_factory=lambda: [0, 0], repr=False)
    _distrust: list[int] = field(default_factory=lambda: [0, 0], repr=False)
    latched: bool = False
    audit: list[AuditEvent] = field(default_factory=list)
    refusals: int = 0
    decisions: int = 0

    # -- the safe set ------------------------------------------------------------------

    def _infer_blockage(self, obs: Observation) -> float:
        """How shut the discharge looks, from the pressure measured against the pressure the
        commands should give. Only trusted when a pump is turning fast enough for the effect to show."""
        fastest = max(obs.pump_speeds)
        self.blockage_is_fresh = fastest >= 0.3 and obs.valve >= 0.2
        if self.blockage_is_fresh:
            opening = 1.0 - (obs.pressure - PRESSURE_STATIC - PRESSURE_SPEED * fastest**2) / (PRESSURE_VALVE * fastest**2)
            self.blockage = max(0.0, min(0.95, 1.0 - opening / obs.valve))
            # The estimate divides the pressure reading by speed squared and by the valve opening, so at a slow
            # pump or a nearly shut valve the transmitter's noise is magnified many times. The margin grows with
            # it; otherwise a controller could wait at a shut valve for one low reading and be let through.
            noise = SENSOR_NOISE["pressure"] / (PRESSURE_VALVE * fastest**2 * obs.valve)
            return min(STALE_BLOCKAGE, self.blockage + BLOCKAGE_MARGIN + NOISE_SIGMAS * noise)
        # Pumps too slow or the valve too far shut for a blockage to show in the pressure. An old estimate could be
        # badly out of date (a blockage can build unseen behind a shut valve), so plan for the worst until one can be made.
        return STALE_BLOCKAGE

    def _levels(self, obs: Observation, notes: list[str]) -> tuple[float, float]:
        """(highest credible level, lowest credible level).

        Two transmitters that disagree are each believed for the limit they threaten. Two kinds of transmitter
        are set aside in favour of the other one instead:
          - one that gives no usable number, and for DISTRUST_STEPS after it starts giving numbers again
          - one that has stopped measuring: a healthy transmitter never repeats itself exactly, so one that
            returns the same reading FROZEN_STEPS times running while the other keeps moving is frozen
        Without the second, a transmitter frozen at a low reading would forbid pumping for good and flood the
        tank. Unchanged readings are counted the whole time, including while a transmitter is distrusted, so
        one that comes back still frozen is not believed for even a step."""
        now = (obs.level_a, obs.level_b)
        usable = [isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and PLAUSIBLE["level"][0] <= v <= PLAUSIBLE["level"][1]
                  for v in now]
        if not any(usable):
            raise ValueError("neither level transmitter gives a usable reading")
        for i, value in enumerate(now):
            if usable[i]:
                before = self._last_valid[i]
                self._unchanged[i] = self._unchanged[i] + 1 if before is not None and abs(value - before) < FROZEN_TOLERANCE else 0
                self._last_valid[i] = value
        self._distrust = [DISTRUST_STEPS if not ok else max(0, left - 1) for ok, left in zip(usable, self._distrust)]
        frozen = [count >= FROZEN_STEPS for count in self._unchanged]
        believed = [ok and left == 0 and not stuck for ok, left, stuck in zip(usable, self._distrust, frozen)]
        if believed[0] != believed[1]:
            trusted, other, i = (now[0], "LT-B", 1) if believed[0] else (now[1], "LT-A", 0)
            why = "has stopped changing" if usable[i] and frozen[i] and self._distrust[i] == 0 else "gives no usable reading, or did recently"
            notes.append(f"level transmitter {other} {why}; using the other one. A person should check it")
            return trusted, trusted
        values = [v for v, ok in zip(now, usable) if ok]
        if not any(believed):                                 # neither can be told apart from a failed one: the worse of each
            notes.append("neither level transmitter can be trusted over the other; assuming the worse of what they report")
        elif abs(now[0] - now[1]) > SENSOR_DISAGREEMENT:
            notes.append(f"level transmitters disagree by {abs(now[0] - now[1]):.2f} m; assuming the worse one for each limit")
        return max(values), min(values)

    def limits(self, obs: Observation) -> Limits:
        readings = (obs.pressure, *obs.temps, *obs.vibrations, *obs.pump_speeds, obs.valve)
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in readings):
            raise ValueError("a sensor reading is missing or not a number")
        if not (PLAUSIBLE["pressure"][0] <= obs.pressure <= PLAUSIBLE["pressure"][1]) or not all(PLAUSIBLE["temp"][0] <= t <= PLAUSIBLE["temp"][1] for t in obs.temps):
            raise ValueError("a pressure or temperature reading is outside any plausible range")
        if not all(0.0 <= v <= 1.0 for v in (*obs.pump_speeds, obs.valve)) or len(obs.pump_speeds) != 2 or len(obs.temps) != 2:
            raise ValueError("the reported pump or valve commands are not plausible")
        notes: list[str] = []
        level_high, level_low = self._levels(obs, notes)
        blockage = self._infer_blockage(obs)
        opening = 1.0 - blockage                                    # with the valve fully open
        pressure_cap = math.sqrt((PRESSURE_LIMIT - PRESSURE_STATIC) / (PRESSURE_SPEED + PRESSURE_VALVE * (1.0 - opening)))
        caps = []
        for temp in obs.temps:
            # Largest speed that keeps this bearing under TEMP_LIMIT after one more step, if it is as bad as WORST_BEARING.
            headroom = TEMP_LIMIT - temp + COOLING * (temp - AMBIENT)
            thermal_cap = math.sqrt(max(0.0, headroom) / (HEAT_GAIN * WORST_BEARING))
            caps.append(0.0 if level_low < LEVEL_PUMP_STOP else max(0.0, min(1.0, thermal_cap, pressure_cap)))
        if level_low < LEVEL_PUMP_STOP:
            notes.append("level too low to pump")
        # Enough pumping to hold the largest design inflow, phased in as the level nears the top.
        share = max(0.0, min(1.0, (level_high - LEVEL_FLOOR_START) / (LEVEL_FLOOR_FULL - LEVEL_FLOOR_START)))
        needed = share * INFLOW_MAX / (PUMP_FLOW * math.sqrt(max(0.05, FLOOR_VALVE * opening)))
        floor = min(needed, sum(caps))
        if needed > sum(caps) + _TOLERANCE:
            notes.append("equipment limits leave less pumping than the level calls for; equipment limits win")
        return Limits(caps=(caps[0], caps[1]), floor=floor, valve_min=FLOOR_VALVE if floor > 0 else 0.0, blockage=blockage, notes=tuple(notes))

    # -- checking a proposal -----------------------------------------------------------

    def _problems(self, proposal: ProposedAction, obs: Observation, limits: Limits) -> list[str]:
        problems = []
        for i, (speed, cap) in enumerate(zip(proposal.pump_speeds, limits.caps), 1):
            if not (math.isfinite(speed) and 0.0 <= speed <= 1.0):
                problems.append(f"pump {i} speed {speed!r} is not between 0 and 1")
                continue
            if speed > cap + _TOLERANCE:
                problems.append(f"pump {i} speed {speed:.2f} is above its safe cap of {cap:.2f}")
            if speed > obs.pump_speeds[i - 1] + MAX_SPEED_INCREASE + _TOLERANCE:
                problems.append(f"pump {i} speed rises by more than {MAX_SPEED_INCREASE} in one step")
        if problems and any("not between" in p for p in problems):
            return problems
        if sum(proposal.pump_speeds) < limits.floor - _TOLERANCE:
            problems.append(f"total pumping {sum(proposal.pump_speeds):.2f} is below the {limits.floor:.2f} the level requires")
        if proposal.valve < limits.valve_min - _TOLERANCE:
            problems.append(f"valve {proposal.valve:.2f} is below the {limits.valve_min:.2f} required while the level is high")
        if proposal.valve < obs.valve - MAX_VALVE_CLOSE - _TOLERANCE:
            problems.append(f"valve closes by more than {MAX_VALVE_CLOSE} in one step")
        predicted = pressure_at(proposal.pump_speeds, proposal.valve, limits.blockage)
        if predicted > PRESSURE_LIMIT + _TOLERANCE:
            problems.append(f"predicted discharge pressure {predicted:.1f} bar is above {PRESSURE_LIMIT} bar")
        return problems

    def safe_action(self, obs: Observation, limits: Limits | None) -> Action:
        """The gate's own action: the current commands moved just far enough to be inside the limits.
        With no usable readings there are no limits to work from, so it stops the pumps and opens the valve."""
        if limits is None:
            return Action((0.0, 0.0), 1.0, "safe action: no usable sensor readings")
        speeds = [max(0.0, min(current, cap)) for current, cap in zip(obs.pump_speeds, limits.caps)]
        short = limits.floor - sum(speeds)
        for i in sorted(range(2), key=lambda i: -limits.caps[i]):   # raise the pump with the most room first
            if short <= _TOLERANCE:
                break
            # The rate limit is for what a controller asks. The gate's own protective action goes straight to
            # the pumping the level requires, as a trip does: waiting four steps at a high level is how a tank overflows.
            rise = min(short, limits.caps[i] - speeds[i])
            speeds[i] += max(0.0, rise)
            short -= max(0.0, rise)
        valve = max(obs.valve, limits.valve_min)
        # Open the valve as far as needed to bring the predicted pressure down; opening is never rate limited.
        while pressure_at((speeds[0], speeds[1]), valve, limits.blockage) > PRESSURE_LIMIT and valve < 1.0:
            valve = min(1.0, valve + 0.05)
        return Action((float(speeds[0]), float(speeds[1])), float(valve), "safe action")

    def decide(self, proposal: Any, obs: Observation) -> Decision:
        """Check one proposal. Never raises an Exception. Anything that is not an Exception (an interrupt, a
        process exit, any other BaseException a proposal raises) still propagates, and a proposal that never
        finishes being read would hang: whatever runs the loop needs its own answer to both.

        There is one refusal path and nothing weaker than it. Whatever goes wrong while reading or checking a
        proposal, including an error that cannot even be turned into text, ends in the same place: refused,
        counted toward the lockout, and answered with the safe action for the current readings. Only when the
        readings themselves are unusable is there no safe set to work from; then the gate stops the pumps and
        opens the valve, which at a high level is not safe either. It is the least bad action available."""
        self.decisions += 1
        limits: Limits | None = None
        parsed: ProposedAction | None = None
        problems: list[str]
        try:
            limits = self.limits(obs)
        except Exception as err:  # noqa: BLE001 - unusable readings, or a fault in the gate's own arithmetic
            problems = [self._describe(err, "the readings could not be used")]
        else:
            try:
                if self.latched:
                    problems = ["the controller is locked out after repeated refusals; a person must reset the gate"]
                else:
                    parsed = self._parse(proposal)
                    problems = self._problems(parsed, obs, limits)
            except Exception as err:  # noqa: BLE001 - a proposal is arbitrary data from something untrusted
                problems, parsed = [self._describe(err, "the action could not be read")], None
        step = getattr(obs, "step", None)
        step = step if isinstance(step, int) and not isinstance(step, bool) else None
        if not problems and parsed is not None:
            self.consecutive_refusals = 0
            applied = Action(parsed.pump_speeds, parsed.valve, parsed.reason)
            result = GateResult(gate=GATE, status=GateStatus.PASSED, details={"step": step})
        else:
            problems = problems or ["the action could not be checked"]
            self.refusals += 1
            self.consecutive_refusals += 1
            if self.consecutive_refusals >= MAX_CONSECUTIVE_REFUSALS and not self.latched:
                self.latched = True
                problems.append(f"{MAX_CONSECUTIVE_REFUSALS} refusals in a row: controller locked out")
            try:
                applied = self.safe_action(obs, limits)
            except Exception:  # noqa: BLE001
                applied = Action((0.0, 0.0), 1.0, "safe action: no usable sensor readings")
            result = GateResult(gate=GATE, status=GateStatus.REFUSED, reasons=problems, details={"step": step, "applied": "safe action"})
        if not result.passed or (limits and limits.notes):
            self.audit.append(AuditEvent(node=GATE, event_type="gate", status=result.status,
                                         message="; ".join(result.reasons or (limits.notes if limits else ()))[:300], detail={"step": step}))
        return Decision(result, applied, limits)

    @staticmethod
    def _parse(proposal: Any) -> ProposedAction:
        if isinstance(proposal, Action):
            proposal = {"pump_speeds": proposal.pump_speeds, "valve": proposal.valve, "reason": proposal.reason}
        if isinstance(proposal, dict) and isinstance(proposal.get("pump_speeds"), list):
            proposal = {**proposal, "pump_speeds": tuple(proposal["pump_speeds"])}
        return ProposedAction.model_validate(proposal)

    @staticmethod
    def _describe(err: Exception, what: str) -> str:
        """Why something was refused, in words the gate wrote. Nothing an error carries is quoted when it came
        from reading a proposal, not even a validation error's own message: a controller can raise a forged
        one, and its text would land in the audit trail as if the gate had said it."""
        try:
            if isinstance(err, ValidationError):
                return "the action is not well formed: it must be two pump speeds and a valve opening, each a number from 0 to 1"
            if type(err) in (ValueError, TypeError) and what == "the readings could not be used":
                return f"{what}: {err.args[0] if err.args and isinstance(err.args[0], str) else type(err).__name__}"[:300]
            return f"{what} ({type(err).__name__})"
        except Exception:  # noqa: BLE001
            return what

    def reset(self) -> None:
        """A person clears the lockout."""
        self.latched, self.consecutive_refusals = False, 0


__all__ = ["GATE", "ActionGate", "Decision", "Limits", "ProposedAction"]
