"""SoccerSim strategy entry point and primary match logic.

Structure, from high level to low level:
- main.py (this file): match strategy. ``play()`` dispatches through the Phase
  state machine to ``_act_*`` functions. Each function selects an attacker,
  usually the player nearest the ball, and invokes Player actions directly.
- player.py: Player control handle and high-level actions such as ``attack``,
  ``take_kickoff``, ``move_to_position``, and ``walk_to``. Add new skills there.
- utils/: movement, geometry, and obstacle-avoidance helpers such as
  ``opponent_goal``, ``dist``, and ``angle_to``.
- framework/: platform plumbing that users normally do not modify.

To change the playing style, primarily edit the Phase state machine, ``_act_*``
behaviors, and positioning formulas in this file.
"""

from __future__ import annotations

import logging
import math
from enum import Enum

from booster_agent_framework import AgentBase

from .framework.agent import SoccerAgentMixin
from .framework.types import KICKING_TEAM_NONE, Context, GameState, SetPlay
from .param import *
from .player import Player
from .utils import angle_to, clamp_inside_field, dist, own_goal


_log = logging.getLogger(__name__)


# ======================================================================
# Phase state machine: match phase classification
# ======================================================================


class Phase(Enum):
    """Top-level match phase controlling normal play, restarts, and stops."""
    NORMAL = "normal"              # Normal contest while PLAYING
    OUR_KICKOFF = "our_kickoff"    # Our kickoff during early SET/PLAYING
    OPP_KICKOFF = "opp_kickoff"    # Opponent kickoff; keep clear
    OUR_SET_PLAY = "our_set_play"  # Our free kick, corner, or goal kick
    OPP_SET_PLAY = "opp_set_play"  # Opponent set play; keep clear
    READY = "ready"                # Move into READY positions
    STOPPED = "stopped"            # Non-kickoff SET, INITIAL, FINISHED, or stopped


def get_phase(context: Context) -> Phase:
    """Determine the current phase from the GameController state."""
    g = context.game
    if g is None:
        return Phase.STOPPED

    state = g.state

    # READY: move to ready positions.
    if state == GameState.READY:
        return Phase.READY

    # PLAYING: normal play or an active kickoff/set play.
    if state == GameState.PLAYING and not g.stopped:
        kicking_team_known = g.kicking_team != KICKING_TEAM_NONE

        # For a set play, kicking_team identifies the team taking it. While the
        # taker is still unknown, treat the restart as the opponent's: retreating
        # is the conservative read of R-06 and P-04, whereas charging in risks a
        # 30 s penalty for touching the ball first.
        if g.set_play != SetPlay.NONE:
            if kicking_team_known and g.kicking_team == context.team_id:
                return Phase.OUR_SET_PLAY
            return Phase.OPP_SET_PLAY

        # During the kickoff countdown, kicking_team identifies the taker. An
        # unknown taker is also treated as the opponent; every waiting position
        # in _act_opp_kickoff already sits outside the center circle.
        if g.secondary_time > 0:
            if kicking_team_known and g.kicking_team == context.team_id:
                return Phase.OUR_KICKOFF
            return Phase.OPP_KICKOFF

        # Normal play.
        return Phase.NORMAL

    # Remain stationary during SET, INITIAL, FINISHED, or a stoppage.
    return Phase.STOPPED

def get_set_play_type(context: Context) -> SetPlay:
    """Return the active set-play type, or ``SetPlay.NONE`` when unavailable.

    This reads the GameController's ``set_play`` field without identifying the
    taking team. :func:`get_phase` distinguishes OUR_SET_PLAY from OPP_SET_PLAY;
    this function only identifies the type.

    The seven possible values from framework.types.SetPlay are:
    - ``NONE``: no set play, such as normal play or a kickoff
    - ``DIRECT_FREE_KICK``: a direct free kick that may score immediately
    - ``INDIRECT_FREE_KICK``: another player must touch the ball before a goal
    - ``PENALTY_KICK``: a penalty kick
    - ``THROW_IN``: a kick-in from touch
    - ``GOAL_KICK``: a goal kick
    - ``CORNER_KICK``: a corner kick
    """
    g = context.game
    if g is None:
        return SetPlay.NONE
    return g.set_play


# ======================================================================
# Agent entry point
# ======================================================================


class SoccerSimAgent(SoccerAgentMixin, AgentBase):
    """3v3 SoccerSim agent."""

    player_class = Player

    def init_store(self, store) -> None:
        _log.info("init_store called")
        store.prev_phase = None       # Previous phase, used to detect transitions
        store.cur_phase = None
        store.normal_attacker = None  # Locked normal-play attacker
        store.normal_guard = None     # Locked normal-play guard
        store.receive_since = None
        store.last_ball = None
        store.kickoff_plan = None
        store.roles = {}
        store.defending = False
        store.defense_clear_since = None
        store.defense_presser = None
        store.opponent_carrier = None
        store.pass_plan = None
        store.pass_cooldown = 0.0
        store.attack_slot = None
        store.attack_slot_until = 0.0
        store.restart_guard = None
        # Restart bookkeeping for our kickoff and our set plays. ``origin`` is
        # the official ball placement, ``kick_at`` records where the ball sat
        # when it first left that spot, which is the taker's first touch, and
        # ``second_touch`` is the receiver's touch more than 0.5 m out (G-03).
        store.restart_origin = None
        store.restart_taker = None
        store.restart_receiver = None
        store.restart_kick_at = None
        store.restart_second_touch = None
        store.restart_phase = None    # Phase the restart bookkeeping belongs to
        store.set_play_type = None    # Set play type seen on the previous frame

    @staticmethod
    def play(context: Context, players: list[Player], store) -> None:
        phase = get_phase(context)
        store.prev_phase = store.cur_phase
        store.cur_phase = phase

        # Draw per-frame visualizations.
        _analyze_and_draw(context, players, store)

        # Draw the current phase as a label just outside the field.
        from .framework import debugdraw
        g = context.game
        game_state = g.state.value if g is not None else "none"
        set_play = g.set_play.value if g is not None else "none"
        secondary_time = g.secondary_time if g is not None else 0.0
        debugdraw.text(
            0.0, context.field.width / 2.0 + 0.2,
            f"phase={phase.value} state={game_state} set={set_play} secondary={secondary_time:.1f}",
            rgb=(1.0, 1.0, 0.0), ns="phase",
        )

        # Handle readiness and retain only players that can act this frame.
        # ensure_ready asynchronously gets up or switches to walk mode without
        # moving. Penalized players also prepare so they can rejoin immediately.
        # Penalized or unready players are excluded from role assignment to avoid
        # selecting an attacker who cannot move.
        active: list[Player] = []
        for p in players:
            ready = p.ensure_ready()
            if p.is_penalized:
                p.action = "penalized"     # May prepare, but cannot move
                p.stop()
            elif not ready:
                p.action = "fallen" if p.is_fallen else "switching_mode"
            elif p.pose is None:
                p.action = "no_pose"       # Exclude players with unknown positions
                p.stop()
            else:
                active.append(p)

        # Dispatch the team once per phase; _act_* owns team-wide role assignment.
        if phase == Phase.NORMAL:
            _act_normal(context, active, store)
        elif phase == Phase.OUR_KICKOFF:
            _clear_normal_sticky(store)
            _act_our_restart(context, active, store, is_kickoff=True)
        elif phase == Phase.OPP_KICKOFF:
            _clear_normal_sticky(store)
            _act_opp_kickoff(context, active)
        elif phase == Phase.OUR_SET_PLAY:
            _clear_normal_sticky(store)
            _act_our_restart(context, active, store, is_kickoff=False)
        elif phase == Phase.OPP_SET_PLAY:
            _clear_normal_sticky(store)
            _act_opp_set_play(context, active, store)
        elif phase == Phase.READY:
            _clear_normal_sticky(store)
            _act_ready(context, active, store)
        elif phase == Phase.STOPPED:
            _clear_normal_sticky(store)
            for p in active:
                p.action = "stopped"
                p.stop()

        # Draw every teammate last, including penalized, unready, and stopped
        # players, so markers remain visible during states such as SET.
        for p in players:
            _draw_teammate_marker(p)


def _clear_normal_sticky(store) -> None:
    store.pass_plan = None
    store.attack_slot = None
    store.normal_attacker = None
    store.normal_guard = None


# ======================================================================
# Shared selection helpers
# ======================================================================


def _player_dist_to_position(p: Player, target: tuple[float, float]) -> float:
    """Return infinity when the player's position is unknown."""
    pose = p.pose
    if pose is None:
        return math.inf
    return dist(pose.x, pose.y, *target)


def _player_dist_to_ball(context: Context, p: Player) -> float:
    """Return a player's distance to the ball's current position."""
    ball = context.ball
    if ball is None:
        return math.inf
    return _player_dist_to_position(p, (ball.x, ball.y))


def _select_closest_attacker(
    context: Context,
    players: list[Player],
    preferred_id: int | None = None,
) -> Player | None:
    """Select the player with the lowest effective distance to the ball.

    ``preferred_id`` keeps the previous frame's attacker unless another player
    is clearly closer, which prevents distance ranking from swapping roles every
    frame and interrupting cross-frame actions.
    """
    ranked = [(p, _player_dist_to_ball(context, p)) for p in players]
    if not ranked:
        return None
    best, best_dist = min(ranked, key=lambda item: item[1])
    preferred = next((item for item in ranked if item[0].id == preferred_id), None)
    if (
        preferred is not None
        and preferred[1] <= best_dist + ATTACKER_KEEP_DIST_MARGIN_M
    ):
        return preferred[0]
    return best


def _select_guard(
    context: Context,
    players: list[Player],
    preferred_id: int | None = None,
) -> Player | None:
    """Select the player nearest our goal, with the same stickiness rule.

    The guard choice used to be recomputed every frame, so two defenders whose
    distances were almost equal swapped roles constantly and kept cancelling
    each other's walk commands.
    """
    gx, gy = own_goal(context)
    ranked = [(p, _player_dist_to_position(p, (gx, gy))) for p in players]
    if not ranked:
        return None
    best, best_dist = min(ranked, key=lambda item: item[1])
    preferred = next((item for item in ranked if item[0].id == preferred_id), None)
    if preferred is not None and preferred[1] <= best_dist + GUARD_KEEP_DIST_MARGIN_M:
        return preferred[0]
    return best


# ======================================================================
# Normal play
# ======================================================================


def _lane_space(context, start, end) -> float:
    """Minimum opponent distance to the complete pass/shot segment."""
    dx, dy = end[0]-start[0], end[1]-start[1]
    length2 = max(dx*dx + dy*dy, 1e-9)
    clearance = math.inf
    for robot in context.opponents.values():
        q = robot.pose
        if q is None:
            continue
        t = max(0.0, min(1.0, ((q.x-start[0])*dx+(q.y-start[1])*dy)/length2))
        clearance = min(clearance, dist(q.x, q.y, start[0]+t*dx, start[1]+t*dy))
    return clearance


def _role_bounds(context, role):
    f = context.field
    edge = -f.length/2 + f.penalty_area_length
    if role == "keeper":
        return (-f.length/2+ROLE_MARGIN_M, edge-ROLE_MARGIN_M,
                -f.penalty_area_width/2+ROLE_MARGIN_M,
                f.penalty_area_width/2-ROLE_MARGIN_M)
    if role == "midfield":
        return (edge+ROLE_MARGIN_M, f.circle_radius+ROLE_MARGIN_M,
                -f.width/2+ROLE_MARGIN_M, f.width/2-ROLE_MARGIN_M)
    return (f.circle_radius-ROLE_MARGIN_M,
            f.length/2-f.goal_area_length,
            -f.width/2+ROLE_MARGIN_M, f.width/2-ROLE_MARGIN_M)


def _role_point(context, role, x, y):
    lo, hi, bottom, top = _role_bounds(context, role)
    return (max(lo, min(hi, x)), max(bottom, min(top, y)))


def _stable_roles(context, players, store):
    """Retain available identities, filling vacancies without global reshuffles."""
    available = {p.id: p for p in players}
    # Keep nominal assignments through temporary falls/penalties. A missing
    # keeper gets a temporary deputy without rewriting the nominal identities.
    roles = dict(store.roles)
    unused = [p for p in players if p.id not in roles.values()]
    for role in ("keeper", "striker", "midfield"):
        if role not in roles and unused:
            player = (max(unused,key=lambda p:p.pose.x) if role == "striker"
                      else min(unused,key=lambda p:p.pose.x))
            roles[role] = player.id
            unused.remove(player)
    store.roles = roles
    active = {role:available[pid] for role,pid in roles.items() if pid in available}
    if "keeper" not in active and active:
        deputy_role = min(active,key=lambda role:active[role].pose.x)
        active["keeper"] = active.pop(deputy_role)
    return active


def _formation(context, roles, carrier):
    """Choose open diagonal outlets with separation and triangle area costs."""
    ball = context.ball
    targets = {}
    for role in ("keeper", "midfield", "striker"):
        player = roles.get(role)
        if player is None:
            continue
        base_x = {"keeper": ball.x-ATTACK_REAR_M,
                  "midfield": ball.x-ROLE_SUPPORT_M,
                  "striker": ball.x+ATTACK_LEAD_M}[role]
        if role == "keeper":
            base_x = min(base_x, -context.field.length/2+context.field.penalty_area_length-ROLE_MARGIN_M)
        candidates = [_role_point(context, role, base_x+dx, y)
                      for dx in (-ROLE_SUPPORT_M, 0.0, ROLE_SUPPORT_M)
                      for y in (-ATTACK_WIDTH_M, -ORGANIZER_WIDTH_M,
                                ORGANIZER_WIDTH_M, ATTACK_WIDTH_M)]
        def score(point):
            lane = min(_lane_space(context, (ball.x, ball.y), point), PASS_MAX_M)
            travel = dist(player.pose.x, player.pose.y, *point)
            others = [(q.pose.x, q.pose.y) for q in roles.values() if q is not player]
            spacing = min((dist(*point, *q) for q in others), default=ATTACK_REAR_M)
            shape_penalty = 0.0
            if len(others) == 2:
                a, b = others
                baseline = max(dist(*a, *b), ROLE_MARGIN_M)
                altitude = abs((b[0]-a[0])*(point[1]-a[1])-(b[1]-a[1])*(point[0]-a[0])) / baseline
                shape_penalty = max(0.0, SHAPE_MIN_ALTITUDE_M-altitude)*SHAPE_PENALTY
            shape_penalty += max(0.0, SHAPE_MIN_SPACING_M-spacing)*SHAPE_PENALTY
            area = 0.0
            if targets:
                q = list(targets.values())[-1]
                area = abs((q[0]-ball.x)*(point[1]-ball.y)-(q[1]-ball.y)*(point[0]-ball.x))
            return lane + min(spacing, ATTACK_REAR_M) + min(area, ROLE_AREA_CAP) - ROLE_TRAVEL_COST*travel - shape_penalty
        if player is carrier:
            targets[role] = (player.pose.x, player.pose.y)
        else:
            targets[role] = max(candidates, key=score)
    return targets


def _opponent_in_control(context, players, store):
    """Estimate possession from observed opponent proximity, with hysteresis."""
    ball = context.ball
    candidates = [(rid, robot, dist(robot.pose.x, robot.pose.y, ball.x, ball.y))
                  for rid, robot in context.opponents.items() if robot.pose is not None]
    if not candidates:
        store.opponent_carrier = None
        return None
    nearest = min(candidates, key=lambda item: item[2])
    previous = next((item for item in candidates if item[0] == store.opponent_carrier), None)
    if previous is not None and previous[2] <= nearest[2]+POSSESSION_HYSTERESIS_M:
        nearest = previous
    our_distance = min((_player_dist_to_ball(context,p) for p in players), default=math.inf)
    threshold = OPP_CONTROL_M + (POSSESSION_HYSTERESIS_M if previous is not None else 0.0)
    if nearest[2] > threshold or nearest[2] > our_distance+POSSESSION_HYSTERESIS_M:
        store.opponent_carrier = None
        return None
    store.opponent_carrier = nearest[0]
    return nearest[1]


def _defense_needed(context, players, store, opponent):
    """Keep defending through loose balls; leave only after sustained recovery."""
    ball = context.ball
    ours = min((_player_dist_to_ball(context,p) for p in players), default=math.inf)
    theirs = min((dist(q.pose.x,q.pose.y,ball.x,ball.y)
                  for q in context.opponents.values() if q.pose is not None), default=math.inf)
    threat = opponent is not None or (ball.x < DEFENSE_ENTER_X and ours > DEFENSE_CONTROL_M)
    recovered = opponent is None and ours < DEFENSE_CONTROL_M and theirs > ours+DEFENSE_RECOVERY_MARGIN_M
    cleared = ball.x > DEFENSE_EXIT_X and opponent is None
    if threat:
        store.defending = True
        store.defense_clear_since = None
    elif store.defending:
        if recovered or cleared:
            if store.defense_clear_since is None:
                store.defense_clear_since = context.now
            if context.now-store.defense_clear_since >= DEFENSE_RECOVERY_S:
                store.defending = False
                store.defense_presser = None
        else:
            store.defense_clear_since = None
    return store.defending


def _defend_carrier(context, roles, opponent, store):
    """Closest outfielder engages, second covers, keeper protects the goal."""
    ball = context.ball
    gx, gy = own_goal(context)
    outfield = [p for role,p in roles.items() if role != "keeper"]
    presser = _select_closest_attacker(context,outfield,store.defense_presser)
    store.defense_presser = presser.id if presser is not None else None
    pressure_origin = (ball.x,ball.y)
    if opponent is not None:
        pressure_origin = (opponent.pose.x,opponent.pose.y)
    dx,dy = gx-pressure_origin[0],gy-pressure_origin[1]
    length = max(math.hypot(dx,dy),ROLE_MARGIN_M)
    for role, player in roles.items():
        if role == "keeper":
            player.guard()
            player.action = "keeper:protect_goal"
        elif player is presser:
            if (_player_dist_to_ball(context,player) < DEFENSE_CONTROL_M
                    or (player.is_kicking and _player_dist_to_ball(context,player) < KICK_EXIT_M)):
                # Recover a loose ball and clear away from our goal, toward a
                # wide outlet; never aim a defensive kick at our own goal.
                target = clamp_inside_field(context, ball.x+DEFENSE_CLEAR_FORWARD_M,
                    -ATTACK_WIDTH_M if ball.y >= 0 else ATTACK_WIDTH_M, margin=ROLE_MARGIN_M)
                player.kick(angle_to(ball.x,ball.y,*target),DEFENSE_CLEAR_POWER)
                player.action = role+":recover_clear"
            else:
                offset = DEFENSE_TACKLE_OFFSET_M if _player_dist_to_ball(context,player) < DEFENSE_ENGAGE_M else PRESS_STANDOFF_M
                point = clamp_inside_field(context,
                    pressure_origin[0]+dx/length*offset,
                    pressure_origin[1]+dy/length*offset, margin=ROLE_MARGIN_M)
                player.walk_to(point, face=angle_to(player.pose.x,player.pose.y,ball.x,ball.y))
                player.action = role+":press"
        else:
            # Cover a dangerous receiver between ball and goal; otherwise cover
            # the central second ball behind the presser. No attacking zone clamp.
            threats = [q for q in context.opponents.values() if q.pose is not None
                       and q is not opponent and q.pose.x < ball.x]
            if threats:
                mark = min(threats,key=lambda q:dist(q.pose.x,q.pose.y,gx,gy)).pose
                mx,my = gx-mark.x,gy-mark.y
                span = max(math.hypot(mx,my),ROLE_MARGIN_M)
                point = (mark.x+mx/span*DEFENSE_MARK_M,mark.y+my/span*DEFENSE_MARK_M)
            else:
                point = (ball.x+dx/length*DEFENSE_COVER_M,
                         ball.y+dy/length*DEFENSE_COVER_M)
            if presser is not None and dist(*point,presser.pose.x,presser.pose.y) < SHAPE_MIN_SPACING_M:
                point = (point[0],point[1]+(-DEFENSE_COVER_WIDTH_M if ball.y >= 0 else DEFENSE_COVER_WIDTH_M))
            player.move_to_position(clamp_inside_field(context,*point,margin=ROLE_MARGIN_M))
            player.action = role+":cover_receiver"


def _received_control(context, receiver, store):
    """Require sustained proximity, not a single near-ball frame."""
    if receiver is None or _player_dist_to_ball(context,receiver) > RECEIVE_CONTROL_M:
        store.receive_since = None
        return False
    if store.receive_since is None or store.receive_since[0] != receiver.id:
        store.receive_since = (receiver.id,context.now)
    return context.now-store.receive_since[1] >= RECEIVE_SETTLE_S


def _lost_ball_defense(context, roles, store):
    store.pass_plan = None
    store.kickoff_plan = None
    store.receive_since = None
    # No blind kicks or extrapolated possession: recover a conservative shape.
    gx,_ = own_goal(context)
    for role,player in roles.items():
        if role == "keeper":
            target = (gx+GUARD_LINE_DEPTH_M,0.0)
        else:
            target = (gx+context.field.penalty_area_length+ROLE_SUPPORT_M,
                      -ORGANIZER_WIDTH_M if role == "midfield" else ORGANIZER_WIDTH_M)
        player.move_to_position(clamp_inside_field(context,*target,margin=ROLE_MARGIN_M))
        player.action = role+":lost_ball_retreat"


def _organized_kickoff(context, players, store):
    """Striker lays off to midfield; preserve the handoff into normal play."""
    roles = _stable_roles(context, players, store)
    striker, midfield = roles.get("striker"), roles.get("midfield")
    if striker is None or midfield is None or context.ball is None:
        for player in players:
            player.stop()
        return
    ball = context.ball
    plan = store.kickoff_plan
    if plan is None:
        target = (-KICKOFF_RECEIVE_BACK_M, KICKOFF_RECEIVE_SIDE_M)
        other = (-KICKOFF_RECEIVE_BACK_M, -KICKOFF_RECEIVE_SIDE_M)
        target = max((target,other),key=lambda q:_lane_space(context,(ball.x,ball.y),q))
        plan = {"origin":(ball.x,ball.y),"target":target,"sent":False,
                "expires":context.now+KICKOFF_HANDOFF_S}
        store.kickoff_plan = plan
    moved = dist(ball.x,ball.y,*plan["origin"]) >= RESTART_TOUCH_DETECT_M
    normal = store.cur_phase == Phase.NORMAL
    if normal and (context.now > plan["expires"] or
            (plan["sent"] and moved and _received_control(context,midfield,store))):
        striker.release_kick()
        store.normal_attacker = midfield.id
        store.kickoff_plan = None
        return False
    for role,player in roles.items():
        if role == "keeper":
            player.guard()
    if moved:
        striker.release_kick()
        if normal:
            targets = _formation(context,roles,midfield)
            striker.move_to_position(targets["striker"])
        else:
            striker.stop()  # Do not cross halfway before official release.
        striker.action = "striker:kickoff_run"
        # Receive without auto-shooting, and without treating distance as proof
        # of an actual touch for the referee's goal qualification.
        midfield.walk_to(_role_point(context,"midfield",ball.x,ball.y), avoid_robots=True)
        midfield.action = "midfield:kickoff_receive"
    else:
        midfield.move_to_position(plan["target"])
        midfield.action = "midfield:kickoff_ready"
        ready = _player_dist_to_position(midfield,plan["target"]) < KICKOFF_RECEIVER_TOL_M
        lane = _lane_space(context,(ball.x,ball.y),plan["target"]) >= PASS_LANE_M
        if ready and lane:
            striker.kick(angle_to(ball.x,ball.y,*plan["target"]),KICKOFF_LAYOFF_POWER)
            plan["sent"] = True
            striker.action = "striker:kickoff_pass"
        else:
            back = angle_to(plan["target"][0],plan["target"][1],ball.x,ball.y)
            striker.walk_to((ball.x+math.cos(back)*RESTART_HOLD_BACK_M,
                             ball.y+math.sin(back)*RESTART_HOLD_BACK_M))
            striker.action = "striker:kickoff_wait"
    return True


def _act_normal(context: Context, players: list[Player], store) -> None:
    if not players:
        return
    roles = _stable_roles(context, players, store)
    ball = context.ball
    if ball is None:
        _lost_ball_defense(context, roles, store)
        return
    opponent = _opponent_in_control(context, players, store)
    was_defending = store.defending
    if _defense_needed(context, players, store, opponent):
        store.pass_plan = None
        store.kickoff_plan = None
        if not was_defending:
            for player in players:
                player.release_kick()
        _defend_carrier(context, roles, opponent, store)
        return
    if store.kickoff_plan is not None:
        if _organized_kickoff(context, players, store):
            return
    # Only players whose role zone covers the ball may chase it. The striker
    # can press back into midfield, but never replaces the keeper in the box.
    candidates = []
    for role, player in roles.items():
        lo, hi, bottom, top = _role_bounds(context, role)
        if role == "striker":
            lo = context.field.circle_radius-ROLE_PRESS_BACK_M
        if lo <= ball.x <= hi and bottom <= ball.y <= top:
            candidates.append(player)
    if not candidates:
        # Zones guide positioning, never leave a loose ball unassigned.
        candidates = [p for role,p in roles.items() if role != "keeper"] or list(roles.values())
    carrier = _select_closest_attacker(context, candidates, store.normal_attacker)
    if carrier is not None:
        store.normal_attacker = carrier.id
    targets = _formation(context, roles, carrier)
    by_id = {p.id: p for p in players}
    plan = store.pass_plan
    if plan is not None:
        sender_id, receiver_id, target, expires, origin = plan
        sender, receiver = by_id.get(sender_id), by_id.get(receiver_id)
        moved = dist(ball.x, ball.y, *origin) > PASS_CONTROL_M
        near = _received_control(context, receiver, store)
        stolen = any(q.pose is not None and dist(q.pose.x,q.pose.y,ball.x,ball.y) < PASS_CONTROL_M
                     for q in context.opponents.values())
        if sender is None or receiver is None or context.now > expires or stolen or (moved and near):
            store.pass_plan = None
            store.pass_cooldown = context.now+PASS_COOLDOWN_S
            if sender is not None:
                sender.release_kick()
        else:
            for role, player in roles.items():
                if player is sender and not moved:
                    if _lane_space(context, (ball.x,ball.y), target) >= PASS_LANE_M:
                        player.kick(angle_to(ball.x,ball.y,*target), PASS_POWER)
                        player.action = role+":pass"
                    else:
                        player.stop()
                        store.pass_plan = None
                elif player is receiver:
                    point = clamp_inside_field(context,ball.x,ball.y,margin=ROLE_MARGIN_M) if moved else target
                    player.move_to_position(point)
                    player.action = role+":receive"
                else:
                    player.move_to_position(targets[role])
                    player.action = role+":support"
            return
    for role, player in roles.items():
        if player is not carrier:
            if role == "keeper" and (ball.x < ORGANIZER_DANGER_X or carrier is None):
                player.guard()
            else:
                player.move_to_position(targets[role])
            player.action = role+":support"
    if carrier is None:
        return
    role = next(role for role,p in roles.items() if p is carrier)
    aim = carrier.aim_point()
    shot = (role != "keeper" and dist(ball.x,ball.y,*aim) <= SHOT_PREFERRED_RANGE_M
            and _lane_space(context,(ball.x,ball.y),aim) >= PASS_LANE_M)
    if shot:
        carrier.attack()
        carrier.action = role+":shoot"
        return
    preferences = {"keeper": ("midfield", "striker"),
                   "midfield": ("striker", "keeper"),
                   "striker": ("midfield", "keeper")}
    if context.now >= store.pass_cooldown and _player_dist_to_ball(context,carrier) < PASS_CONTROL_M:
        for receiver_role in preferences[role]:
            receiver = roles.get(receiver_role)
            if receiver is None:
                continue
            target = targets[receiver_role]
            length = dist(ball.x,ball.y,*target)
            if (PASS_MIN_M <= length <= PASS_MAX_M
                    and _player_dist_to_position(receiver,target) < PASS_CONTROL_M
                    and _lane_space(context,(ball.x,ball.y),target) >= PASS_LANE_M
                    and all(q.pose is None or dist(q.pose.x,q.pose.y,*target) > PASS_TARGET_CLEAR_M
                            for q in context.opponents.values())):
                store.receive_since = None
                store.pass_plan = (carrier.id,receiver.id,target,context.now+PASS_DURATION_S,(ball.x,ball.y))
                carrier.kick(angle_to(ball.x,ball.y,*target),PASS_POWER)
                carrier.action = role+":pass"
                return
    # No open pass: make a controlled forward push rather than parking on
    # the ball indefinitely. Power is separate from shooting power.
    point = clamp_inside_field(context,ball.x+PROGRESS_DISTANCE_M,
        ball.y*PROGRESS_CENTER_GAIN,margin=ROLE_MARGIN_M)
    if _player_dist_to_ball(context,carrier) <= KICK_ENTER_M:
        carrier.kick(angle_to(ball.x,ball.y,*point),PROGRESS_POWER)
    else:
        carrier.walk_to((ball.x,ball.y),avoid_robots=True)
    carrier.action = role+":advance"


# ======================================================================
# Opponent restarts: retreat, then re-enter once the official phase changes
# ======================================================================


def _act_opp_kickoff(context: Context, players: list[Player]) -> None:
    """Guard the goal while the others wait outside the center circle.

    The waiting points sit past OPP_KICKOFF_WAIT_M from the ball, which clears
    both the 1.5 m center circle and the 3 m no-activity radius, and they are
    laterally staggered so two players do not queue on the same line.
    """
    if not players:
        return
    guard = _select_guard(context, players)
    if guard is not None:
        guard.guard()
        players = [p for p in players if p is not guard]

    ball = context.ball
    if ball is None:
        for p in players:
            p.action = "opp_kickoff:hold"
            p.stop()
        return

    for i, p in enumerate(players):
        side = 1.0 if i % 2 == 0 else -1.0
        target = _kickoff_wait_point(context, ball, side * OPP_KICKOFF_WAIT_LATERAL_M)
        p.action = "opp_kickoff:wait"
        p.move_to_position(target)


def _kickoff_wait_point(
    context: Context, ball, lateral: float,
) -> tuple[float, float]:
    """Return a waiting point legal for an opponent kickoff.

    The point must clear three separate constraints at once:

    * P-04/R-07: farther than 1.45 m from the ball, with margin.
    * The center circle: outside ``circle_radius`` around the kickoff mark.
    * M-05: farther than 3 m from the ball, so waiting does not count as being
      inactive next to the ball.

    The search starts at the preferred distance and keeps stepping back along
    -x until a point satisfies all of them, so the result is always legal even
    when the ball sits near our own goal.
    """
    field = context.field
    half_l = field.length / 2.0
    half_w = field.width / 2.0
    clearance = max(field.circle_radius, OPP_SET_PLAY_CLEARANCE_M) + CIRCLE_MARGIN_M
    lat = clamp_inside_field(context, 0.0, lateral, margin=0.5)[1]

    x = ball.x - max(OPP_KICKOFF_WAIT_M, clearance + 1.5)
    for _ in range(10):
        x = max(-half_l + 0.6, x)
        far_from_ball = math.hypot(x - ball.x, lat - ball.y) >= clearance
        outside_circle = math.hypot(x, lat) >= field.circle_radius + CIRCLE_MARGIN_M
        our_half = x < 0.0
        if far_from_ball and outside_circle and our_half:
            return (x, lat)
        x -= 0.5

    return (max(-half_l + 0.6, x), lat)


def _act_opp_set_play(context: Context, players: list[Player], store) -> None:
    """Keep a keeper on the goal line, retreat everyone else, and never touch.

    A player already outside the referee's 1.45 m line may hold, but waiting at
    that line risks a touch inside it once positioning error is added, so it
    keeps backing off to OPP_SET_PLAY_HOLD_M. Players still inside retreat
    straight out along the ball-to-player ray, which is the shortest legal exit.

    Keep one locked keeper near the goal, subject to the same clearance as
    every other player. Do not assume an undocumented goal-line tolerance.
    """
    if not players:
        return

    ball = context.ball
    if store.prev_phase != Phase.OPP_SET_PLAY:
        store.restart_guard = None
    keeper = next((p for p in players if p.id == store.restart_guard), None)
    if keeper is None:
        keeper = _select_guard(context, players)
    store.restart_guard = keeper.id if keeper is not None else None
    if keeper is not None:
        keeper.action = "opp_set:keeper"
        keeper.guard(on_line=True)
        players = [p for p in players if p is not keeper]

    if ball is None:
        for p in players:
            p.action = "opp_set:hold"
            p.stop()
        return

    for i, p in enumerate(players):
        pose = p.pose
        if pose is None:
            p.stop()
            continue
        away = dist(pose.x, pose.y, ball.x, ball.y)
        if away >= OPP_SET_PLAY_HOLD_M:
            p.action = "opp_set:hold"
            p.stop()
            continue

        side = 1.0 if i % 2 == 0 else -1.0
        target = _retreat_point(
            context, ball.x, ball.y,
            OPP_SET_PLAY_WAIT_M, side * OPP_SET_PLAY_WAIT_LATERAL_M,
        )
        p.action = "opp_set:retreat"
        p.move_to_position(target)


def _retreat_point(
    context: Context,
    ball_x: float,
    ball_y: float,
    distance: float,
    lateral: float,
) -> tuple[float, float]:
    """Return a point ``distance`` from the ball, shifted along our goal side.

    The point is placed between the ball and our own goal, offset sideways by
    ``lateral`` so several players spread out instead of stacking, then clamped
    inside the field.
    """
    gx, gy = own_goal(context)
    dx, dy = gx - ball_x, gy - ball_y
    span = math.hypot(dx, dy)
    if span < 1e-6:
        ux, uy = -1.0, 0.0
    else:
        ux, uy = dx / span, dy / span
    target = (ball_x + ux * distance, ball_y + uy * distance + lateral)
    return clamp_inside_field(
        context, *target, margin=OPP_SET_PLAY_FIELD_MARGIN_M,
    )


# ======================================================================
# Our restarts: kickoff, kick-in, goal kick, corner, free kicks
# ======================================================================
#
# Current rule: a goal by the restarting team only counts when at least two
# robots have touched the ball and at least one of those touches happened more
# than 0.5 m from the official restart spot. The rule survives ball_free, so the
# bookkeeping must too. A first-touch shot therefore always wastes the goal.
#
# From this strategy's view the two touches are:
#   1. the taker's layoff pass, aimed at a receiver standing well over 0.5 m
#      from the spot;
#   2. the receiver's touch, which is automatically the ">0.5 m" touch.
# The restart spot is the official placement and never the ball's own drift.
#
# While restricted, the non-takers wait clear of the ball and keep facing it so
# they stay active (M-05). Everything runs while ``set_play`` is still reported,
# which keeps the actions inside the official restart window.


def _act_our_restart(
    context: Context, players: list[Player], store, *, is_kickoff: bool,
) -> None:
    """Organize our kickoff or set play around a two-touch layoff.

    Until the ball leaves the official restart spot only the taker acts on it:
    it holds a short distance behind the ball and passes to a receiver that is
    already far enough away. Once the ball has left the spot, the nearest
    player attacks while the guard covers the goal.
    """
    if is_kickoff:
        _organized_kickoff(context, players, store)
        return
    if not players:
        return

    first_touch = _restart_update(context, store, is_kickoff=is_kickoff)
    origin = store.restart_origin
    pass_target = _restart_pass_target(context, store, is_kickoff=is_kickoff)

    # The taker is whoever is closest to the official spot; that is also the
    # robot the kickoff/set-play formation brings to the ball.
    taker = next((p for p in players if p.id == store.restart_taker), None)
    if taker is None:
        taker = _nearest_spot(players, origin) if origin is not None else None
    if taker is not None:
        store.restart_taker = taker.id

    if not first_touch:
        if taker is not None:
            _restart_taker_action(
                context, taker, store, pass_target=pass_target,
            )
            rest = [p for p in players if p is not taker]
        else:
            rest = list(players)

        # Pick a receiver that is not the taker and that already sits far enough
        # from the spot, then keep it in place for the pass.
        receiver = _select_restart_receiver(
            context, rest, origin, pass_target,
        )
        if receiver is not None:
            in_position = (
                origin is not None
                and dist(receiver.pose.x, receiver.pose.y, *origin)
                >= RESTART_SECOND_TOUCH_DIST_M
            )
            receiver.action = "restart:receive" if in_position else "restart:go"
            receiver.move_to_position(pass_target)
            if store.restart_receiver is None:
                store.restart_receiver = receiver.id
            rest = [p for p in rest if p is not receiver]

        _assign_rest(rest, "restart:wait", _restart_wait_points(context, store))
        return

    # Second phase: the ball is live, so the nearest player challenges it.
    attacker = _select_closest_attacker(context, players)
    if attacker is not None:
        attacker.action = "restart:attack"
        attacker.attack()
        players = [p for p in players if p is not attacker]

    rest = list(players)
    if rest:
        guard = _select_guard(context, rest)
        if guard is not None:
            guard.guard()
            rest = [p for p in rest if p is not guard]
    _assign_rest(rest, "restart:wait", _restart_wait_points(context, store))


def _assign_rest(
    players: list[Player],
    action: str,
    targets: list[tuple[float, float]],
) -> None:
    """Give every leftover player one waiting target."""
    for p, target in zip(players, targets):
        p.action = action
        p.move_to_position(target)
    for p in players[len(targets):]:
        p.action = action
        p.stop()


def _restart_update(context: Context, store, *, is_kickoff: bool) -> bool:
    """Record the restart spot and first touch; return whether the ball is live.

    The spot is captured on the first frame the official restart is visible and
    the first touch is recorded while the ball is still near that spot. Both
    survive later phases because ball_free does not revive a wasted goal.
    """
    phase = store.cur_phase
    ball = context.ball
    set_play = get_set_play_type(context)

    first_frame = getattr(store, "restart_phase", None) != phase
    if first_frame:
        store.restart_phase = phase

    if is_kickoff:
        # A kickoff restarts after a kickoff countdown, not after set-play text
        # that the referee may already have cleared on this frame.
        if first_frame or store.set_play_type != set_play:
            _reset_restart(store)
        store.set_play_type = set_play
    elif set_play != SetPlay.NONE and store.set_play_type != set_play:
        # A different set-play type means a different restart. Re-entering the
        # same type keeps the current spot and touch record.
        _reset_restart(store)
        store.set_play_type = set_play

    if ball is None:
        return store.restart_kick_at is not None
    if store.restart_origin is None:
        store.restart_origin = (ball.x, ball.y)
        return False
    if (
        store.restart_kick_at is None
        and dist(ball.x, ball.y, *store.restart_origin)
        >= RESTART_TOUCH_DETECT_M
    ):
        store.restart_kick_at = (ball.x, ball.y)
    return store.restart_kick_at is not None


def _reset_restart(store) -> None:
    store.restart_origin = None
    store.restart_taker = None
    store.restart_receiver = None
    store.restart_kick_at = None
    store.restart_second_touch = None


def _restart_pass_target(
    context: Context, store, *, is_kickoff: bool = False,
) -> tuple[float, float]:
    """Return the layoff receiving point, well beyond the 0.5 m rule.

    The point sits in front of the ball on the attacking side and is offset
    across the field by a full metre-scale distance, so the receiver is far
    outside the 0.5 m circle around the restart spot and the pass never travels
    toward our own goal (G-04).

    During our kickoff the receiver must also stay in our own half and outside
    the centre circle until the referee confirms the kickoff (P-01/P-02). A lead
    point past the halfway line would send a teammate across it before ball_free,
    which is an ``illegalPosition`` penalty worth 30 s, so the point is pulled
    back to our side and pushed clear of the circle.
    """
    ball = context.ball
    if ball is None:
        return (0.0, 0.0)
    origin = store.restart_origin or (ball.x, ball.y)
    lateral = RESTART_PASS_LATERAL_M
    if origin[1] >= 0.0:
        lateral = -lateral

    # G-04: the first kick must never travel toward our own goal. Forcing the
    # receiving point to stay at or in front of the ball guarantees the kick
    # direction has no -x component, so it cannot head for our goal line. Near a
    # corner the forward lead simply collapses to a purely sideways pass instead
    # of being clamped behind the ball.
    half_length = context.field.length / 2.0
    half_width = context.field.width / 2.0
    tx = max(origin[0], min(origin[0] + RESTART_PASS_DIST_M, half_length - 0.5))
    ty = origin[1] + lateral
    ty = max(-half_width + 0.5, min(half_width - 0.5, ty))

    if is_kickoff:
        tx, ty = _clamp_to_own_half(
            context, tx, ty, origin, clear_circle=True,
        )
    return (tx, ty)


def _clamp_to_own_half(
    context: Context,
    tx: float,
    ty: float,
    origin: tuple[float, float],
    *,
    clear_circle: bool,
) -> tuple[float, float]:
    """Pull a target point into our own half and clear of the centre circle.

    Used while our own kickoff is not yet confirmed: a teammate may not cross
    the halfway line or enter the centre circle before the referee frees the
    ball (P-01/P-02). The point is mirrored to our side first, then pushed
    radially out of the circle so the receiver is legal as well as useful.
    """
    half_width = context.field.width / 2.0
    tx = min(tx, -RESTART_KICKOFF_HALF_MARGIN_M)
    ty = max(-half_width + 0.5, min(half_width - 0.5, ty))
    if not clear_circle:
        return (tx, ty)

    radius = context.field.circle_radius + CIRCLE_MARGIN_M
    dx, dy = tx - origin[0], ty - origin[1]
    span = math.hypot(dx, dy)
    if span >= radius:
        return (tx, ty)
    # Push straight out from the kickoff mark; the point is already in our half,
    # so the radial exit keeps it there.
    ux, uy = (dx / span, dy / span) if span > 1e-6 else (-1.0, 0.0)
    return (origin[0] + ux * radius, origin[1] + uy * radius)


def _select_restart_receiver(
    context: Context,
    players: list[Player],
    origin: tuple[float, float] | None,
    pass_target: tuple[float, float],
) -> Player | None:
    """Return the best available receiver for the layoff pass.

    Prefer someone already outside the 0.5 m circle around the spot, and among
    those the one closest to the pass target, so the pass is short and the
    touch is legal.
    """
    candidates = [p for p in players if p.pose is not None]
    if not candidates:
        return None

    def score(p: Player) -> tuple[int, float]:
        pose = p.pose
        clear = (
            0 if origin is not None
            and dist(pose.x, pose.y, *origin) >= RESTART_SECOND_TOUCH_DIST_M
            else 1
        )
        return clear, dist(pose.x, pose.y, *pass_target)

    return min(candidates, key=score)


def _restart_wait_points(
    context: Context, store,
) -> list[tuple[float, float]]:
    """Return waiting points that stay clear of the ball and out of the way.

    During our own kickoff the points must also sit outside the centre circle,
    because a non-taker inside the circle before ball_free is a P-03 pick-up.
    The lateral offset alone only cleared the 1.5 m radius by about 0.2 m, which
    leaves no room for positioning error and robot body width, so each point is
    pushed radially out to the same ``CIRCLE_MARGIN_M`` clearance used elsewhere.
    """
    ball = context.ball
    base = store.restart_origin or (
        (ball.x, ball.y) if ball is not None else (0.0, 0.0)
    )
    spots = [
        (base[0] - RESTART_CLEAR_M, base[1] - 1.2),
        (base[0] - RESTART_CLEAR_M, base[1] + 1.2),
    ]

    radius = context.field.circle_radius + CIRCLE_MARGIN_M
    if store.cur_phase == Phase.OUR_KICKOFF:
        # Only a kickoff spots the ball inside the circle; a corner or throw-in
        # leaves these points untouched.
        pushed: list[tuple[float, float]] = []
        for sx, sy in spots:
            dx, dy = sx - base[0], sy - base[1]
            span = math.hypot(dx, dy)
            if span < 1e-6:
                pushed.append((sx, sy - radius))
                continue
            ux, uy = dx / span, dy / span
            # Grow the offset until it reaches the required radius, keeping the
            # original direction so the two points stay spread apart.
            scale = max(span, radius)
            pushed.append((base[0] + ux * scale, base[1] + uy * scale))
        spots = pushed

    return [clamp_inside_field(context, *s, margin=0.4) for s in spots]


def _restart_taker_action(
    context: Context,
    taker: Player,
    store,
    *,
    pass_target: tuple[float, float] | None = None,
) -> None:
    """Hold the taker short of the ball and play the layoff pass.

    The taker stops behind the ball so it cannot shove it off the official spot
    before the restart, and the kick direction aims at the receiver instead of
    the goal, so the first touch can never be a shot that wastes the restart.

    ``pass_target`` is the same point the receiver is sent to. Recomputing it
    here would ignore the kickoff constraint and aim at a spot across the
    halfway line, which is exactly what P-02 forbids before ball_free.
    """
    pose = taker.pose
    if pose is None:
        taker.stop()
        return

    ball = context.ball
    target = pass_target if pass_target is not None else _restart_pass_target(context, store)
    if ball is not None and dist(pose.x, pose.y, ball.x, ball.y) > KICK_ENTER_M:
        # Out of kick range: park just behind the ball on the pass line. The
        # staging point has to be clamped inside the field, because a corner or
        # the goal line pushes the ideal spot out of bounds and an unreachable
        # target used to burn most of the 10 s restart window. Once the taker
        # reaches this point it is inside kick range, so the next frame passes.
        back = angle_to(target[0], target[1], ball.x, ball.y)
        hold = clamp_inside_field(
            context,
            ball.x + math.cos(back) * RESTART_HOLD_BACK_M,
            ball.y + math.sin(back) * RESTART_HOLD_BACK_M,
            margin=RESTART_HOLD_MARGIN_M,
        )
        taker.action = "restart:taker_go"
        taker.walk_to(hold)
        return

    taker.action = "restart:pass"
    if ball is None:
        taker.stop()
        return
    taker.kick(angle_to(ball.x, ball.y, *target), KICK_POWER_RESTART_PASS)


def _nearest_spot(
    players: list[Player], target: tuple[float, float],
) -> Player | None:
    """Return the player closest to a field position."""
    candidates = [p for p in players if p.pose is not None]
    if not candidates:
        return None
    return min(candidates, key=lambda p: dist(p.pose.x, p.pose.y, *target))


# ======================================================================
# READY: on-field formation before SET
# ======================================================================


def _act_ready(context: Context, players: list[Player], store) -> None:
    """Move each player to a ready position.

    Slots are assigned by current position rather than by list index: when a
    teammate is penalized or fallen, the remaining players keep the same roles
    instead of stepping into each other's slots.
    """
    store.kickoff_plan = None
    store.pass_plan = None
    store.receive_since = None
    store.defending = False
    store.defense_clear_since = None
    roles = _stable_roles(context,players,store)
    ours = context.game is not None and context.game.kicking_team == context.team_id
    for role,player in roles.items():
        if role == "keeper":
            point = (-context.field.length/2+GUARD_LINE_DEPTH_M,0.0)
        elif ours and role == "striker":
            point = (-KICKOFF_STAGE_M,0.0)
        elif role == "midfield":
            point = (-KICKOFF_RECEIVE_BACK_M,KICKOFF_RECEIVE_SIDE_M)
        else:
            point = (-context.field.circle_radius-CIRCLE_MARGIN_M,-ORGANIZER_WIDTH_M)
        point = clamp_inside_field(context,*point,margin=ROLE_MARGIN_M)
        # Both non-takers remain comfortably outside the centre circle.
        _ready_move(player,point)
        player.action = role+":ready"


def _ready_move(p: Player | None, target: tuple[float, float]) -> None:
    """Walk a ready player to its slot without touching team roles."""
    if p is None:
        return
    p.action = "ready"
    p.walk_to(target, face=0.0, avoid_ball=True, avoid_robots=True)


# ======================================================================
# Match visualization: ball position and each player's distance to the ball
# ======================================================================

def _draw_teammate_marker(p: Player) -> None:
    """Draw teammates in red, using cubes while kicking and spheres otherwise.

    This runs for every player each frame regardless of phase, penalty, or
    readiness. The label contains the player ID and current high-level action
    (``p.action``), with ``[KICK]`` appended while kicking. Shape also indicates
    whether the player is in the kicking state.
    """
    from .framework import debugdraw

    pose = p.pose
    if pose is None:
        return
    red = (1.0, 0.2, 0.2)
    if p.is_kicking:
        debugdraw.cube(pose.x, pose.y, rgb=red, scale=0.38, ns="teammate")
    else:
        debugdraw.point(pose.x, pose.y, rgb=red, scale=0.3, ns="teammate")
    kick_tag = " [KICK]" if p.is_kicking else ""
    label = f"{p.id}:{p.action}{kick_tag}"
    debugdraw.text(pose.x, pose.y, label, rgb=(1.0, 0.9, 0.6), ns="teammate_id")


def _analyze_and_draw(context: Context, players: list[Player], store) -> None:
    """Calculate player-to-ball distances and draw them each frame.

    This no longer depends on the analysis module; distances use the ball's
    current position.
    """
    from .framework import debugdraw

    ball = context.ball

    # Nothing can be drawn when the ball is not visible.
    if ball is None:
        return

    # 1. Draw the ball's current position as a green point.
    debugdraw.point(ball.x, ball.y, rgb=(0.0, 1.0, 0.0), scale=0.2, ns="ball_current")

    # 2. Draw distance labels: red for teammates and blue for opponents.
    for p in players:
        pose = p.pose
        if pose is None:
            continue
        d = dist(pose.x, pose.y, ball.x, ball.y)
        debugdraw.text(
            pose.x + 0.3, pose.y - 0.3, f"{d:.1f}m",
            rgb=(1.0, 0.6, 0.6), ns="dist_ours",
        )
    for r in context.opponents.values():
        pose = r.pose
        if pose is None:
            continue
        d = dist(pose.x, pose.y, ball.x, ball.y)
        debugdraw.text(
            pose.x + 0.3, pose.y - 0.3, f"{d:.1f}m",
            rgb=(0.6, 0.6, 1.0), ns="dist_opp",
        )