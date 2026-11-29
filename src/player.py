"""Player control handle for one robot, designed for direct user editing.

Platform primitives such as ``set_velocity``, ``kick``, ``release_kick``,
``request_mode``, and ``get_up`` delegate to the injected framework
``_backend``. State properties such as ``pose``, ``mode``, ``is_fallen``, and
``penalty`` read from ``self.context`` or the backend.

Movement behaviors such as ``walk_to``, ``face_to``, and ``ensure_ready`` are
also Player methods because they command this player and may need cross-frame
state for hysteresis or avoidance. Pure coordinate calculations such as
``dist``, ``angle_to``, and goal coordinates belong in utils/geom.

Instances live for the entire match, while the framework replaces
``self.context`` every frame. Add custom skills directly to this class.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING

from .framework.types import Context, Penalty, Pose2D
from .framework import debugdraw

from .param import *
from .utils.geom import (
    angle_to,
    clamp,
    clamp_inside_field,
    dist,
    normalize_angle,
    opponent_goal,
    own_goal,
    own_goal_area_center,
)
from .utils.obstacles import collect_obstacles
from .utils.path_planner import plan_global_path

if TYPE_CHECKING:
    from .framework.config import SoccerConfig
    from .framework.robot_backend import RobotBackend


__all__ = ["Player"]


_log = logging.getLogger(__name__)


def _heading_clearance(
    px: float, py: float, heading: float, obstacles: list,
) -> float:
    """Return clearance along a lookahead ray for local obstacle avoidance.

    Only obstacles ahead of (px, py), with projection t > 0, block this heading.
    Ignoring obstacles behind or to the rear prevents a nearby rear obstacle
    from reducing clearance in every direction. Return infinity when clear;
    larger values mean more space and negative values indicate a collision.
    """
    ux, uy = math.cos(heading), math.sin(heading)
    min_clear = math.inf
    for obs in obstacles:
        t = (obs.x - px) * ux + (obs.y - py) * uy
        if t <= 0.0:
            continue                      # Rear obstacles do not block this heading.
        if t > PLAN_LOOKAHEAD:
            t = PLAN_LOOKAHEAD
        nx, ny = px + ux * t, py + uy * t
        clear = math.hypot(obs.x - nx, obs.y - ny) - obs.radius
        if clear < min_clear:
            min_clear = clear
    return min_clear


def _behind_ball(
    ball_x: float, ball_y: float, aim: tuple[float, float], offset: float,
) -> tuple[float, float]:
    """Return a position ``offset`` behind the ball relative to ``aim``.

    This is used as the chase target so the ball lies between the robot and
    ``aim``, naturally aligning the robot on arrival. If ``aim`` coincides with
    the ball and the direction is undefined, return the ball position.
    """
    dx, dy = aim[0] - ball_x, aim[1] - ball_y
    d = math.hypot(dx, dy)
    if d < 1e-6:
        return (ball_x, ball_y)
    ux, uy = dx / d, dy / d              # Unit vector from the ball to aim.
    return (ball_x - ux * offset, ball_y - uy * offset)   # Move away from aim.


def _lane_clearance(
    px: float, py: float, tx: float, ty: float, points: list[tuple[float, float]],
) -> float:
    """Return the smallest distance from any point to the segment px/py -> tx/ty.

    Used to score shot lanes: a lane with a small clearance runs straight into
    an opponent. Return ``math.inf`` for an empty list.
    """
    dx, dy = tx - px, ty - py
    length2 = dx * dx + dy * dy
    best = math.inf
    for ox, oy in points:
        if length2 < 1e-9:
            d = math.hypot(ox - px, oy - py)
        else:
            t = clamp(((ox - px) * dx + (oy - py) * dy) / length2, 0.0, 1.0)
            d = math.hypot(ox - (px + dx * t), oy - (py + dy * t))
        if d < best:
            best = d
    return best


class Player:
    """Handle for one player. Add new skills here.
    """

    def __init__(
        self,
        player_id: int,
        config: "SoccerConfig",
        _backend: "RobotBackend | None",
    ) -> None:
        self.id: int = player_id
        self.config: "SoccerConfig" = config
        self._backend = _backend           # Robot control wrapper; rarely changed
        self.context: Context | None = None

        # Current high-level action for visualization and debugging. Strategy
        # dispatch updates it each frame; actions such as guard refine substates
        # internally. The visualization pass in main.py uses it as a label.
        self.action: str = "init"

        # SDK cache fields updated automatically by the framework backend.
        self._mode: str | None = None
        self._fall_down_state: str | None = None

        # Cross-frame kick hysteresis state.
        self._kicking: bool = False

    # ------------------------------------------------------------------
    # State access
    # ------------------------------------------------------------------

    @property
    def is_kicking(self) -> bool:
        """Return whether the player is currently kicking."""
        return self._kicking

    @property
    def pose(self) -> Pose2D | None:
        ctx = self.context
        if ctx is None:
            return None
        robot = ctx.teammates.get(self.id)
        return None if robot is None else robot.pose

    @property
    def mode(self) -> str | None:
        if self._backend is not None:
            return self._backend.mode
        return self._mode

    @property
    def is_fallen(self) -> bool:
        return self.fall_down_state not in (None, "normal")

    @property
    def fall_down_state(self) -> str | None:
        if self._backend is not None:
            return getattr(self._backend, "fall_down_state", None)
        return self._fall_down_state

    @property
    def penalty(self) -> Penalty:
        ctx = self.context
        game = ctx.game if ctx is not None else None
        if game is None:
            return Penalty.NONE
        state = game.get_player_state(self.config.team_id, self.id)
        return Penalty.NONE if state is None else state.penalty

    @property
    def is_penalized(self) -> bool:
        return self.penalty != Penalty.NONE

    # ------------------------------------------------------------------
    # Chassis control
    # ------------------------------------------------------------------

    def set_velocity(self, vx: float, vy: float, vyaw: float) -> None:
        if self._backend is None:
            _log.debug(
                "player %d set_velocity vx=%.3f vy=%.3f vyaw=%.3f (no backend)",
                self.id, vx, vy, vyaw,
            )
            return
        self._backend.set_velocity(vx, vy, vyaw)

    def stop(self) -> None:
        self.release_kick()
        self.set_velocity(0.0, 0.0, 0.0)

    # ------------------------------------------------------------------
    # Kicking
    # ------------------------------------------------------------------

    def kick(
        self,
        kick_direction: float | None = None,
        power: float = KICK_POWER_DEFAULT,
    ) -> None:
        pose = self.pose
        if pose is None:
            _log.warning("player %d kick skipped: pose unknown", self.id)
            return

        ctx = self.context
        ball = ctx.ball if ctx is not None else None
        if ball is None:
            _log.warning("player %d kick skipped: ball unknown", self.id)
            return

        if kick_direction is None:
            kick_plan = self.plan_kick()
            if kick_plan is None:
                _log.warning("player %d kick skipped: kick plan unavailable", self.id)
                return
            kick_direction, power = kick_plan

        if self._backend is None:
            _log.debug(
                "player %d kick ball=(%.3f, %.3f) dir=%.3f (no backend)",
                self.id, ball.x, ball.y, kick_direction,
            )
            return
        # Transform field coordinates to body coordinates using the current pose.
        dx = ball.x - pose.x
        dy = ball.y - pose.y
        cos_t = math.cos(pose.theta)
        sin_t = math.sin(pose.theta)
        ball_x_body = dx * cos_t + dy * sin_t
        ball_y_body = -dx * sin_t + dy * cos_t
        kick_direction = normalize_angle(kick_direction)
        direction_body = normalize_angle(kick_direction - pose.theta)
        power_clamped = max(KICK_POWER_MIN, min(KICK_POWER_MAX, power))
        self._kicking = True
        self._backend.kick(direction_body, power_clamped, ball_x_body, ball_y_body)

    def plan_kick(self) -> tuple[float, float] | None:
        """Calculate kick direction and power.

        Aim at the clearest point of the opponent's goal mouth instead of the
        goal centre, so a keeper standing in the middle does not block every
        shot. Return ``(kick_direction, kick_power)``, or None when the ball or
        context is unavailable.
        """
        ctx = self.context
        ball = ctx.ball if ctx is not None else None
        if ctx is None or ball is None:
            return None

        aim = self.aim_point()
        kick_direction = angle_to(ball.x, ball.y, *aim)
        kick_power = self._kick_power_for(ball, aim)

        self._draw_kick_target(aim)
        return kick_direction, kick_power

    def _kick_power_for(
        self, ball, aim: tuple[float, float],
    ) -> float:
        """Return a kick power that keeps a long-range shot inside the field.

        A full-power kick from our own half leaves the field on a small aiming
        error, and every miss hands the opponent a throw-in. Beyond
        ``KICK_LONG_RANGE_M`` the power drops to ``KICK_POWER_LONG_RANGE`` so the
        ball still travels toward the goal but stays recoverable.
        """
        base = KICK_POWER_BACKFIELD if self._in_backfield() else KICK_POWER_DEFAULT
        if dist(ball.x, ball.y, *aim) >= KICK_LONG_RANGE_M:
            return min(base, KICK_POWER_LONG_RANGE)
        return base

    def aim_point(self) -> tuple[float, float]:
        """Return the clearest point on the opponent's goal line.

        Candidates are sampled across the goal mouth and scored by the distance
        to the nearest opponent near their goal. The centre gets a small bonus
        so an open goal is still attacked through the middle.
        """
        ctx = self.context
        ball = ctx.ball if ctx is not None else None
        default = opponent_goal(ctx) if ctx is not None else (0.0, 0.0)
        if ctx is None or ball is None:
            return default

        goal_x = ctx.field.length / 2.0 + GOAL_TARGET_DEPTH_M
        half = max(0.0, ctx.field.goal_width / 2.0 - SHOT_EDGE_MARGIN_M)
        if half <= 0.0:
            return default

        # Only opponents near their own goal can block a lane.
        blockers = [
            (r.pose.x, r.pose.y)
            for r in ctx.opponents.values()
            if r.pose is not None and r.pose.x > ball.x
        ]

        samples = max(3, SHOT_AIM_SAMPLES)
        best_target = (goal_x, 0.0)
        best_score = -math.inf
        for i in range(samples):
            frac = -1.0 + 2.0 * i / (samples - 1)
            ty = half * frac
            clearance = _lane_clearance(ball.x, ball.y, goal_x, ty, blockers)
            score = min(clearance, SHOT_LANE_SAFE_M)
            # Nudge toward the centre when two lanes are equally open.
            score -= SHOT_AIM_CENTER_PENALTY * abs(frac)
            if score > best_score:
                best_score = score
                best_target = (goal_x, ty)
        return best_target

    def _goal_target_for_direction(
        self, kick_direction: float,
    ) -> tuple[float, float]:
        """Project the shot direction onto the opponent's goal line for display."""
        ctx = self.context
        ball = ctx.ball if ctx is not None else None
        if ctx is None or ball is None:
            return (0.0, 0.0)

        dx = math.cos(kick_direction)
        if dx <= 1e-6:
            return opponent_goal(ctx)
        goal_x = ctx.field.length / 2.0
        t = max(0.0, (goal_x - ball.x) / dx)
        return (goal_x, ball.y + math.sin(kick_direction) * t)

    def _in_backfield(self) -> bool:
        """Return whether the ball is in our half, where kicks use more power."""
        ctx = self.context
        ball = ctx.ball if ctx is not None else None
        if ctx is None or ball is None:
            return False
        return ball.x < 0

    def _draw_kick_target(self, target: tuple[float, float]) -> None:
        """Mark the kick target selected by plan_kick with an X."""
        from .framework import debugdraw

        x, y = target
        s = KICK_TARGET_MARK_SIZE_M
        debugdraw.line(
            [(x - s, y - s), (x + s, y + s)],
            rgb=(1.0, 0.0, 1.0), ns="kick_target",
        )
        debugdraw.line(
            [(x - s, y + s), (x + s, y - s)],
            rgb=(1.0, 0.0, 1.0), ns="kick_target",
        )

    def release_kick(self) -> None:
        self._kicking = False  # Clear kick hysteresis and cube visualization.
        if self._backend is None:
            _log.debug("player %d release_kick (no backend)", self.id)
            return
        self._backend.release_kick()

    def kick_can_score(self, kick_direction: float) -> bool:
        """Return whether a straight kick in ``kick_direction`` can score.
        """
        ctx = self.context
        ball = ctx.ball if ctx is not None else None
        if ctx is None or ball is None:
            return False

        goal_x = ctx.field.length / 2.0
        dx = math.cos(kick_direction)
        dy = math.sin(kick_direction)
        if dx <= 1e-6:
            return False

        half_goal = ctx.field.goal_width / 2.0
        if half_goal <= 0.0:
            return False
        if ball.x >= goal_x:
            y_at_goal = ball.y
        else:
            t = (goal_x - ball.x) / dx
            if t < 0.0:
                return False
            y_at_goal = ball.y + dy * t
        return -half_goal <= y_at_goal <= half_goal

    # ------------------------------------------------------------------
    # Slow operations, invoked asynchronously to avoid blocking
    # ------------------------------------------------------------------

    @property
    def is_getting_up(self) -> bool:
        """Return whether recovery is queued or still executing in the SDK."""
        return self._backend is not None and self._backend.is_getting_up

    def request_mode(self, mode: str) -> None:
        if self._backend is None:
            _log.debug("player %d request_mode -> %s (no backend)", self.id, mode)
            return
        self._backend.request_mode(mode)

    def get_up(self) -> None:
        if self._backend is None:
            _log.debug("player %d get_up (no backend)", self.id)
            return
        self._backend.get_up()

    # ------------------------------------------------------------------
    # Movement
    # ------------------------------------------------------------------

    def ensure_ready(self) -> bool:
        """Recover from falls and switch to walk mode asynchronously.

        Return whether the player is ready to act during this frame. Mode
        changes must wait for the get-up task, not just a normal fall snapshot.
        """
        if self.is_getting_up:
            return False
        if self.is_fallen:
            self.get_up()
            return False
        if self.mode != "walk":
            self.request_mode("walk")
            return False
        return True

    def face_to(self, target_theta: float) -> None:
        """Turn in place to the target heading."""
        pose = self.pose
        if pose is None:
            self.stop()
            return
        err = normalize_angle(target_theta - pose.theta)
        self.set_velocity(0.0, 0.0, self._angular(err))

    def walk_to(
        self,
        target: tuple[float, float],
        *,
        face: float | None = None,
        avoid_ball: bool = False,
        avoid_robots: bool = False,
        arrive_dist: float = ARRIVE_DIST,
    ) -> bool:
        """Walk toward a target point and return whether it has been reached.

        With ``avoid_ball`` or ``avoid_robots`` enabled, the simplified VFH
        local planner models the ball, robots, and goals as circular obstacles.
        It scans candidate headings and selects the one closest to the target
        that remains collision-free over ``PLAN_LOOKAHEAD``. This handles
        multiple obstacles, concave structures, and symmetric conflicts more
        reliably than single-obstacle detours or potential-field repulsion.

        Nearby targets use omnidirectional walking; distant targets use a
        turn-walk-turn sequence. ``face`` sets the heading near or at the target.
        """
        self.release_kick() # Walking is overridden while kicking, so release first.
        pose = self.pose
        if pose is None:
            self.stop()
            return False

        tx, ty = target
        # Restart restrictions apply to the whole commanded segment, including
        # planner fallbacks. Never rely on the ordinary 0.5 m ball obstacle.
        ctx = self.context
        exclusion = None
        if ctx is not None and ctx.ball is not None and ctx.game is not None:
            from .main import get_phase, Phase
            phase = get_phase(ctx)
            if phase in (Phase.OPP_SET_PLAY, Phase.OPP_KICKOFF):
                radius = OPP_SET_PLAY_CLEARANCE_M + CIRCLE_MARGIN_M
                if phase == Phase.OPP_KICKOFF:
                    radius = max(radius, ctx.field.circle_radius + CIRCLE_MARGIN_M)
                exclusion = (ctx.ball.x, ctx.ball.y, radius)
            elif phase == Phase.OUR_KICKOFF and avoid_ball:
                exclusion = (0.0, 0.0, ctx.field.circle_radius + CIRCLE_MARGIN_M)
        if exclusion is not None:
            cx, cy, radius = exclusion
            rx, ry = pose.x - cx, pose.y - cy
            separation = math.hypot(rx, ry)
            if separation < radius:
                # Leave radially; do not let A* or another obstacle send us
                # sideways or farther into the restricted area.
                if separation < 1e-6:
                    rx, ry, separation = -1.0, 0.0, 1.0
                ux, uy = rx / separation, ry / separation
                exit_x, exit_y = clamp_inside_field(
                    ctx, cx + ux * radius, cy + uy * radius,
                    margin=GLOBAL_FIELD_MARGIN_M,
                )
                if math.hypot(exit_x-cx, exit_y-cy) < radius:
                    self.stop()
                    return False
                heading_body = math.atan2(uy, ux) - pose.theta
                self.set_velocity(MAX_LINEAR * math.cos(heading_body),
                                  MAX_LINEAR * math.sin(heading_body), 0.0)
                return False
            if math.hypot(tx-cx, ty-cy) < radius:
                self.stop()
                return False
        dx = tx - pose.x
        dy = ty - pose.y
        distance = math.hypot(dx, dy)

        if distance < arrive_dist:
            # At the target, turn to the requested heading if needed.
            if face is not None:
                err = normalize_angle(face - pose.theta)
                if abs(err) > 0.1:
                    self.set_velocity(0.0, 0.0, self._angular(err))
                else:
                    self.stop()
            else:
                self.stop()
            return True

        # Prefer global A* planning and fall back to the legacy local planner.
        goal_dir = math.atan2(dy, dx)
        planned_path: list[tuple[float, float]] | None = None
        waypoint: tuple[float, float] | None = None
        ctx = self.context
        if (avoid_ball or avoid_robots) and ctx is not None:
            obstacles = collect_obstacles(
                ctx, self.id,
                ball=avoid_ball, robots=avoid_robots,
                goals=(avoid_ball or avoid_robots),
            )
            if exclusion is not None:
                from .utils.obstacles import Obstacle
                obstacles.append(Obstacle(*exclusion))
            if USE_GLOBAL_PATH_PLANNER:
                planned_path = plan_global_path(
                    ctx,
                    (pose.x, pose.y),
                    (tx, ty),
                    obstacles,
                )
                if planned_path is not None:
                    waypoint = self._path_waypoint(pose, planned_path)
                    heading = angle_to(pose.x, pose.y, waypoint[0], waypoint[1])
                else:
                    heading = self._plan_heading(pose, goal_dir, obstacles)
            else:
                heading = self._plan_heading(pose, goal_dir, obstacles)
        else:
            heading = goal_dir

        if exclusion is not None:
            # Check the entire lookahead segment, not just its endpoint.
            cx, cy, radius = exclusion
            probe = min(distance, PLAN_LOOKAHEAD)
            vx, vy = math.cos(heading) * probe, math.sin(heading) * probe
            t = clamp(((cx-pose.x)*vx + (cy-pose.y)*vy) /
                      max(vx*vx + vy*vy, 1e-9), 0.0, 1.0)
            if math.hypot(pose.x+t*vx-cx, pose.y+t*vy-cy) < radius:
                self.stop()
                return False

        # Visualize the target (green), direct line (gray), planned heading
        # (yellow), and forward lookahead probe (cyan).
        from .framework import debugdraw
        debugdraw.point(tx, ty, rgb=(0.0, 1.0, 0.0), scale=0.15, ns="target")
        debugdraw.line([(pose.x, pose.y), (tx, ty)], rgb=(0.4, 0.4, 0.4), ns="to_target")
        if planned_path is not None and len(planned_path) >= 2:
            debugdraw.line(planned_path, rgb=(0.2, 0.8, 1.0), ns="global_path")
        if waypoint is not None:
            debugdraw.point(
                waypoint[0], waypoint[1],
                rgb=(0.2, 0.8, 1.0), scale=0.12, ns="global_waypoint",
            )
        debugdraw.arrow(
            pose.x, pose.y,
            pose.x + math.cos(heading) * 0.6, pose.y + math.sin(heading) * 0.6,
            rgb=(1.0, 1.0, 0.0), ns="heading",
        )
        debugdraw.line(
            [(pose.x, pose.y),
             (pose.x + math.cos(heading) * PLAN_LOOKAHEAD,
              pose.y + math.sin(heading) * PLAN_LOOKAHEAD)],
            rgb=(0.0, 0.8, 0.8), ns="lookahead",
        )

        if distance <= OMNI_DIST:
            # Nearby: translate along heading while turning toward face.
            wdx, wdy = math.cos(heading) * distance, math.sin(heading) * distance
            cos_t, sin_t = math.cos(pose.theta), math.sin(pose.theta)
            vx = LINEAR_GAIN * (wdx * cos_t + wdy * sin_t)
            vy = LINEAR_GAIN * (-wdx * sin_t + wdy * cos_t)
            speed = math.hypot(vx, vy)
            if speed > MAX_LINEAR:
                vx *= MAX_LINEAR / speed
                vy *= MAX_LINEAR / speed
            vyaw = (
                self._angular(normalize_angle(face - pose.theta))
                if face is not None else 0.0
            )
            self.set_velocity(vx, vy, vyaw)
        else:
            # Distant: turn, walk, and turn along heading.
            angle_err = normalize_angle(heading - pose.theta)
            if abs(angle_err) > TURN_THRESHOLD:
                self.set_velocity(0.0, 0.0, self._angular(angle_err))
            else:
                vx = clamp(
                    LINEAR_GAIN * distance * math.cos(angle_err), 0.0, MAX_LINEAR,
                )
                self.set_velocity(vx, 0.0, self._angular(angle_err))
        return False

    def _path_waypoint(
        self, pose: Pose2D, path: list[tuple[float, float]],
    ) -> tuple[float, float]:
        """Pick a short lookahead waypoint from a planned global path."""
        if not path:
            return (pose.x, pose.y)
        prev = (pose.x, pose.y)
        points = path[1:] if len(path) > 1 else path
        for point in points:
            seg_len = dist(prev[0], prev[1], point[0], point[1])
            if seg_len >= GLOBAL_PATH_LOOKAHEAD_M:
                ratio = GLOBAL_PATH_LOOKAHEAD_M / max(seg_len, 1e-6)
                return (
                    prev[0] + (point[0] - prev[0]) * ratio,
                    prev[1] + (point[1] - prev[1]) * ratio,
                )
            prev = point
        return path[-1]

    def _plan_heading(
        self, pose: Pose2D, goal_dir: float, obstacles: list,
    ) -> float:
        """Choose the clearest candidate heading nearest the target direction.

        Candidates are tested by increasing absolute offset from the target.
        Player ID parity chooses which side is tried first, breaking symmetry
        when two players avoid each other.
        """
        sign_first = 1.0 if self.id % 2 == 0 else -1.0
        best_h = goal_dir
        best_clear = -math.inf

        offsets = [0.0]
        k = 1
        while k * PLAN_STEP <= PLAN_MAX_OFFSET + 1e-9:
            offsets.append(sign_first * k * PLAN_STEP)
            offsets.append(-sign_first * k * PLAN_STEP)
            k += 1

        for off in offsets:
            h = goal_dir + off
            clear = _heading_clearance(pose.x, pose.y, h, obstacles)
            if clear >= PLAN_CLEARANCE:
                return h
            if clear > best_clear:
                best_clear, best_h = clear, h
        return best_h

    # ------------------------------------------------------------------
    # High-level actions called directly by the strategy in main.py
    # ------------------------------------------------------------------


    def block_path_projection(
        self, opponent_id: int,
    ) -> tuple[float, float, float, float] | None:
        """Project this player onto an opponent-to-ball segment.

        Return ``(x, y, perpendicular_distance, segment_parameter_t)``.
        """
        ctx = self.context
        pose = self.pose
        ball = ctx.ball if ctx is not None else None
        opponent = ctx.opponents.get(opponent_id) if ctx is not None else None
        if ctx is None or pose is None or ball is None or opponent is None:
            return None
        opponent_pose = opponent.pose
        if opponent_pose is None:
            return None

        ax, ay = opponent_pose.x, opponent_pose.y
        bx, by = ball.x, ball.y
        vx, vy = bx - ax, by - ay
        length2 = vx * vx + vy * vy
        if length2 < 1e-6:
            return None

        raw_t = ((pose.x - ax) * vx + (pose.y - ay) * vy) / length2
        t = clamp(raw_t, 0.0, 1.0)
        tx = ax + vx * t
        ty = ay + vy * t
        return tx, ty, dist(pose.x, pose.y, tx, ty), raw_t

    def attack(self, kick_target: tuple[float, float] | None = None) -> None:
        """Chase the ball and shoot at the clearest part of the goal.

        Kick hysteresis enters below ENTER and exits above EXIT, where EXIT is
        greater than ENTER, to prevent threshold oscillation. The chase target
        lies ``CHASE_BEHIND_M`` behind the ball on the ball-to-goal line, so a
        player already behind the ball goes straight to it instead of taking a
        wide detour. ``kick_target`` overrides the aim point when given.
        """
        ctx = self.context
        pose = self.pose
        ball = ctx.ball if ctx is not None else None
        if ctx is None or ball is None or pose is None:
            self.stop()
            return
        explicit_target = kick_target is not None
        if kick_target is None:
            kick_target = self.aim_point()

        d = dist(pose.x, pose.y, ball.x, ball.y)
        self._kicking = d <= (KICK_EXIT_M if self._kicking else KICK_ENTER_M)
        if self._kicking:
            kick_plan = self.plan_kick()
            if kick_plan is None:
                self.stop()
                return
            kick_direction, kick_power = kick_plan
            if explicit_target:
                kick_direction = angle_to(ball.x, ball.y, *kick_target)
                kick_power = self._kick_power_for(ball, kick_target)
            self.kick(kick_direction, kick_power)
        else:
            self.release_kick()
            # Chase slightly behind the ball on the shot line. Once the player is
            # already behind that line, aim straight at the ball so it does not
            # arc around the ball before it can be struck.
            stage = _behind_ball(ball.x, ball.y, kick_target, CHASE_BEHIND_M)
            to_goal = angle_to(ball.x, ball.y, kick_target[0], kick_target[1])
            ux, uy = math.cos(to_goal), math.sin(to_goal)
            offset = (pose.x - ball.x) * ux + (pose.y - ball.y) * uy
            if offset <= CHASE_BEHIND_M:
                stage = (ball.x, ball.y)
            self.walk_to(stage)

    def guard(self, on_line: bool = False) -> None:
        """Guard the goal from the ball-to-goal line.

        The stance shadows the ball laterally instead of sitting at a fixed
        spot, so side shots are covered. Depth and lateral travel are clamped to
        the goal mouth so the keeper never chases the ball out of position.

        ``on_line`` requests a deep defensive stance inside planner bounds.
        Restart clearance still applies; no goal-line exemption is assumed.
        """
        ctx = self.context
        pose = self.pose
        home = own_goal_area_center(ctx) if ctx is not None else None
        if home is None or pose is None:
            self.action = "guard:stop"
            self.stop()
            return

        ball = ctx.ball if ctx is not None else None
        gx, gy = own_goal(ctx)

        # Stand on the line from the ball to the goal centre.
        target = home
        if ball is not None:
            dx, dy = gx - ball.x, gy - ball.y
            span = math.hypot(dx, dy)
            if span >= 1e-6:
                ux, uy = dx / span, dy / span
                depth = clamp(span / 2.0, GUARD_LINE_DEPTH_M, GUARD_MAX_DEPTH_M)
                target = (
                    gx - ux * depth,
                    clamp(gy - uy * depth, -GUARD_MAX_LATERAL_M, GUARD_MAX_LATERAL_M),
                )

        if on_line:
            # Use a reachable defensive target; walk_to enforces clearance.
            lateral = 0.0
            if ball is not None:
                lateral = (ball.y - gy) * GUARD_LINE_TRACK_M
            target = (
                gx + max(GUARD_LINE_OFFSET_M, GLOBAL_FIELD_MARGIN_M),
                clamp(lateral, -GUARD_LINE_LATERAL_M, GUARD_LINE_LATERAL_M),
            )

        # Face the ball for faster reactions, or the opponent's goal if unseen.
        face = 0.0
        if GUARD_FACE_BALL and ball is not None:
            face = angle_to(
                pose.x, pose.y, ball.x, ball.y,
            )

        self.action = "guard:ball" if ball is not None else "guard:home"
        debugdraw.point(
            target[0], target[1], rgb=(0.0, 0.6, 1.0), scale=0.2, ns="guard_home",
        )
        self.walk_to(target, face=face, avoid_ball=True, avoid_robots=True)

    def support(self) -> None:
        """Support the attack from in front of the ball, or fall back on defence.

        Standing on the ball-to-own-goal line put the third robot next to our
        own goal, which is a second defender rather than a passing option. While
        the ball is advanced, the support player instead takes a spot ahead of
        the ball and offset to the side, so the attacker can lay the ball off.
        """
        ctx = self.context
        ball = ctx.ball if ctx is not None else None
        if ctx is None or ball is None:
            self.stop()
            return

        gx, gy = own_goal(ctx)
        if ball.x >= SUPPORT_FORWARD_MIN_BALL_X:
            lateral = -SUPPORT_FORWARD_LATERAL_M if ball.y >= 0.0 else SUPPORT_FORWARD_LATERAL_M
            target = (
                ball.x + SUPPORT_FORWARD_AHEAD_M,
                ball.y + lateral,
            )
            self.action = "support:forward"
            self.move_to_position(clamp_inside_field(ctx, *target, margin=0.4))
            return

        dx, dy = gx - ball.x, gy - ball.y
        d = math.hypot(dx, dy)
        if d < 1e-6:
            ux, uy = -1.0, 0.0
        else:
            ux, uy = dx / d, dy / d
        along = min(SUPPORT_DIST_M, d)
        target = (ball.x + ux * along, ball.y + uy * along)
        self.action = "support:line"
        self.move_to_position(clamp_inside_field(ctx, *target, margin=0.3))

    def take_kickoff(self, kick_target: tuple[float, float] | None = None) -> None:
        """Stage behind the ball for our restart, then approach and kick."""
        ctx = self.context
        pose = self.pose
        ball = ctx.ball if ctx is not None else None
        if ctx is None or ball is None or pose is None:
            self.stop()
            return
        if kick_target is None:
            kick_target = self.aim_point()
        kick_dir = angle_to(ball.x, ball.y, *kick_target)
        cos_k, sin_k = math.cos(kick_dir), math.sin(kick_dir)
        rel_x, rel_y = pose.x - ball.x, pose.y - ball.y
        behind = rel_x * cos_k + rel_y * sin_k          # Negative is our side.
        lateral = abs(-rel_x * sin_k + rel_y * cos_k)
        if behind > KICKOFF_FRONT_MARGIN or lateral > KICKOFF_LATERAL_TOL:
            stage = (
                ball.x - cos_k * KICKOFF_STAGE_M,
                ball.y - sin_k * KICKOFF_STAGE_M,
            )
            self.release_kick()
            self.walk_to(stage, face=kick_dir, avoid_ball=True)
        else:
            self.attack(kick_target)

    def move_to_position(self, target: tuple[float, float] | None) -> None:
        """Move to a support/defense position while facing and avoiding the ball."""
        if target is None:
            self.stop()
            return
        face = None
        ctx = self.context
        pose = self.pose
        ball = ctx.ball if ctx is not None else None
        if ball is not None and pose is not None:
            face = angle_to(pose.x, pose.y, ball.x, ball.y)
        self.release_kick()
        self.walk_to(target, face=face, avoid_ball=True, avoid_robots=True)

    @staticmethod
    def _angular(err: float) -> float:
        return clamp(ANGULAR_GAIN * err, -MAX_ANGULAR, MAX_ANGULAR)