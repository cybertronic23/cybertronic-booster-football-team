"""Central configuration point for strategy tuning.

This module contains tunable strategy, movement, kicking, and obstacle
avoidance parameters. Existing values were moved here from their original
modules; make future parameter adjustments here first.
"""

from __future__ import annotations

import math


# ======================================================================
# Kick power
# ======================================================================

# Player.kick() clamps power to this range. Unsupported values may cause a fall.
KICK_POWER_MIN = 1.0
KICK_POWER_MAX = 10.0

# Kick power during normal play.
KICK_POWER_DEFAULT = 5.0
KICK_POWER_BACKFIELD = 5.0

# Kicks taken from far out are deliberately softer. A 7 m half-field shot at
# full power leaves the field on a small aiming error, and every miss hands the
# opponent a throw-in. Shorter kicks keep the ball in play and let the attacker
# stay on the ball instead of watching it cross the touchline.
KICK_POWER_LONG_RANGE = 3.6      # Power used beyond KICK_LONG_RANGE_M
KICK_LONG_RANGE_M = 7.5          # Ball-to-goal distance treated as long range (m)

# Kick power for the layoff pass that opens our restart. Deliberately softer
# than a shot so the ball reaches the receiver instead of running away.
KICK_POWER_RESTART_PASS = 3.0


# ======================================================================
# Player movement control
# ======================================================================

ARRIVE_DIST = 0.15             # Target arrival threshold (m)
OMNI_DIST = 1.0                # Use omnidirectional control below this distance
TURN_THRESHOLD = 0.5           # Turn in place above this heading error (rad)
MAX_LINEAR = 2.0               # Maximum commanded forward speed (m/s)
MAX_ANGULAR = 2.0              # Maximum commanded angular speed (rad/s)
LINEAR_GAIN = 1.5              # Translation proportional gain
ANGULAR_GAIN = 2.0             # Rotation proportional gain


# ======================================================================
# Player kicking and shot planning
# ======================================================================

KICK_ENTER_M = 2.0             # Enter kicking state below this ball distance
KICK_EXIT_M = 2.5              # Leave kicking state above this ball distance
CHASE_BEHIND_M = 0.35          # Distance behind the ball while chasing

# Shot aiming: sample the goal mouth and prefer the clearest lane.
SHOT_AIM_SAMPLES = 9                # Candidate aim points across the goal mouth
SHOT_EDGE_MARGIN_M = 0.25           # Keep aim points inside the posts (m)
SHOT_AIM_CENTER_PENALTY = 0.15      # Prefer the centre when lanes are equivalent
SHOT_LANE_SAFE_M = 0.6              # Lane clearance treated as fully open (m)


# ======================================================================
# Player skill parameters: guarding and support
# ======================================================================

GUARD_FACE_BALL = True

# Keeper stance. The keeper sits on the ball-to-goal line instead of a fixed
# spot, so side shots are covered, and stays within these limits so it never
# leaves the goal mouth.
GUARD_LINE_DEPTH_M = 0.6            # Distance in front of the goal line (m)
GUARD_MAX_DEPTH_M = 1.6             # Deepest allowed position (m)
GUARD_MAX_LATERAL_M = 1.05          # Maximum lateral tracking from goal centre

# On-line keeper stance used during opponent restarts. The referee exempts a
# robot standing on its own goal line inside the goal-mouth width from the
# 1.45 m restart avoidance radius (R-07/P-04), so this is the only legal way to
# keep someone in front of the goal while the opponent prepares a restart.
GUARD_LINE_OFFSET_M = 0.15          # Stand just inside our own goal line (m)
GUARD_LINE_TRACK_M = 0.55           # Lateral tracking gain toward the ball's y
GUARD_LINE_LATERAL_M = 1.10         # Lateral limit, kept inside the posts (m)

# Support distance from the ball on the defending line. Must stay above the 3 m
# no-activity radius used by the referee (M-05), so the target keeps a margin
# instead of sitting right on the threshold.
SUPPORT_DIST_M = 3.6

# Forward support option used while we are attacking: stand ahead of the ball
# on the opponent's side so the attacker has a passing option instead of a
# second defender next to its own goal.
SUPPORT_FORWARD_MIN_BALL_X = -1.0   # Use the forward option only past this x
SUPPORT_FORWARD_AHEAD_M = 2.0       # How far ahead of the ball to stand
SUPPORT_FORWARD_LATERAL_M = 2.0     # Lateral offset from the ball


# ======================================================================
# Normal-phase strategy
# ======================================================================

ATTACKER_KEEP_DIST_MARGIN_M = 0.3  # Prevent attacker-selection oscillation
GUARD_KEEP_DIST_MARGIN_M = 0.8     # Prevent guard-selection oscillation (m)

FALLEN_COST = 10.0  # Distance penalty assigned to a fallen player (m)


# ======================================================================
# Kickoff and set-play strategy
# ======================================================================

# Kickoff
KICKOFF_STAGE_M = 2.0
KICKOFF_FRONT_MARGIN = 0.1
KICKOFF_LATERAL_TOL = 0.35

# Our restarts (kickoff, kick-in, goal kick, corner, free kick).
# The current rule needs two robots to touch the ball and one touch more than
# 0.5 m from the restart spot. RESTART_SECOND_TOUCH_DIST_M keeps a margin above
# that 0.5 m line so positioning error cannot cancel the goal.
RESTART_SECOND_TOUCH_DIST_M = 0.8   # Receiver must stand this far from the spot
RESTART_PASS_DIST_M = 2.2           # Layoff pass lead along +x (m)
RESTART_PASS_LATERAL_M = 1.5        # Layoff pass offset across the field (m)
RESTART_CLEAR_M = 1.2               # Non-taker waiting distance from the ball (m)

# The taker parks just behind the ball on the pass line. The approach point must
# also be clamped inside the field: near a corner or the goal line the ideal spot
# falls out of bounds, and an unreachable target used to stall the restart for
# most of the 10 s window.
RESTART_HOLD_BACK_M = 0.4           # Taker approach point behind the ball (m)
RESTART_HOLD_MARGIN_M = 0.3         # Field margin for that approach point (m)
RESTART_TOUCH_DETECT_M = 0.15       # Ball movement counted as the first touch (m)

# Our kickoff keeps every non-taker behind the halfway line until the referee
# frees the ball (P-01/P-02). This margin keeps the receiver clearly on our side
# instead of exactly on the line.
RESTART_KICKOFF_HALF_MARGIN_M = 0.5

# Opponent restarts. Retreat well past the 1.45 m limit (P-04) and outside the
# 3 m no-activity radius (M-05), so waiting robots are legal on both counts.
OPP_SET_PLAY_CLEARANCE_M = 1.5      # Hard referee line; never get closer
OPP_SET_PLAY_HOLD_M = 1.75          # Distance to hold once already inside it
OPP_SET_PLAY_WAIT_M = 3.2           # Preferred waiting distance from the ball
OPP_SET_PLAY_WAIT_LATERAL_M = 1.3   # Lateral spread between waiting robots
OPP_SET_PLAY_FIELD_MARGIN_M = 0.3   # Keep waiting points inside the field

OPP_KICKOFF_WAIT_M = 3.4            # Waiting distance during an opponent kickoff
OPP_KICKOFF_WAIT_LATERAL_M = 1.4    # Lateral spread between waiting robots


# ======================================================================
# Positioning and avoidance
# ======================================================================

CIRCLE_MARGIN_M = 0.3               # Clearance kept outside the centre circle


# ======================================================================
# Kick-target geometry
# ======================================================================

GOAL_TARGET_DEPTH_M = 0.25              # Kick target depth inside the goal (m)

# ======================================================================
# Obstacle geometry
# ======================================================================

BALL_OBSTACLE_RADIUS = 0.5              # Ball obstacle radius (m)
OPPONENT_RADIUS = 0.55                  # Opponent robot radius (m)
TEAMMATE_RADIUS = 0.48                  # Teammate robot radius (m)
SAFETY_MARGIN = 0.22                    # General safety margin (m)

GOAL_DEPTH = 0.6                        # Goal depth used for obstacle modeling (m)
POST_RADIUS = 0.18                      # Goal-post radius (m)
NET_RADIUS = 0.20                       # Goal-net sample radius (m)
NET_STEP = 0.35                         # Goal-net sampling interval (m)

START_IGNORE = 0.0                      # Ignore obstacles near the start (m)
TARGET_IGNORE = 0.0                     # Ignore obstacles near the target (m)

# ======================================================================
# Global path planner (A* grid planner)
# ======================================================================

USE_GLOBAL_PATH_PLANNER = True          # Fall back to local VFH when disabled
GLOBAL_GRID_RESOLUTION_M = 0.35         # Grid cell size; smaller is finer (m)
GLOBAL_FIELD_MARGIN_M = 0.25            # Extra field margin for boundary paths (m)
GLOBAL_OBSTACLE_MARGIN_M = 0.10         # Additional obstacle inflation radius (m)
GLOBAL_PATH_LOOKAHEAD_M = 0.9           # Lookahead distance along the path (m)

# ======================================================================
# Local path planner (VFH direction scan)
# ======================================================================

PLAN_LOOKAHEAD = 1.2                    # Forward probe length (m)
PLAN_CLEARANCE = 0.35                   # Minimum clearance for a candidate (m)
PLAN_STEP = math.radians(15)            # Candidate direction scan step (rad)
PLAN_MAX_OFFSET = math.radians(100)     # Maximum offset from target heading (rad)

# ======================================================================
# Visualization
# ======================================================================

KICK_TARGET_MARK_SIZE_M = 0.18
# Coordinated open-play attack (metres and seconds).
PASS_MIN_M = 2.0
PASS_MAX_M = 5.5
PASS_LANE_M = 0.8
PASS_TARGET_CLEAR_M = 1.2
PASS_CONTROL_M = 0.9
PASS_DURATION_S = 4.0
PASS_COOLDOWN_S = 1.5
PASS_POWER = 3.0
ATTACK_WIDTH_M = 2.5
ATTACK_LEAD_M = 2.0
ATTACK_REAR_M = 3.6
ATTACK_SLOT_HOLD_S = 1.0
SHOT_PREFERRED_RANGE_M = 5.0

# Rear distributor joins possession while staying in our half.
ORGANIZER_PRESSURE_M = 1.8
ORGANIZER_DANGER_X = -2.0
ORGANIZER_MAX_X = -0.8
ORGANIZER_WIDTH_M = 1.6
ORGANIZER_MIN_ADVANCE_M = 1.0

# Stable role zones and flexible triangular support.
ROLE_MARGIN_M = 0.35
ROLE_SUPPORT_M = 1.2
ROLE_PRESS_BACK_M = 2.0
ROLE_AREA_CAP = 6.0
ROLE_TRAVEL_COST = 0.2

# Actual-position shape correction and opponent possession estimate.
SHAPE_MIN_ALTITUDE_M = 1.0
SHAPE_MIN_SPACING_M = 1.8
SHAPE_PENALTY = 8.0
OPP_CONTROL_M = 0.8
POSSESSION_HYSTERESIS_M = 0.2
PRESS_STANDOFF_M = 0.8
MIDFIELD_COVER_GAIN = 0.5

# Team defensive transition, recovery and cover (seconds/metres).
DEFENSE_ENTER_X = 0.0
DEFENSE_EXIT_X = 1.5
DEFENSE_CONTROL_M = 0.9
DEFENSE_RECOVERY_MARGIN_M = 0.6
DEFENSE_RECOVERY_S = 0.8
DEFENSE_ENGAGE_M = 1.5
DEFENSE_TACKLE_OFFSET_M = 0.25
DEFENSE_COVER_M = 2.0
DEFENSE_MARK_M = 0.8
DEFENSE_COVER_WIDTH_M = 1.8
DEFENSE_CLEAR_FORWARD_M = 3.0

# Striker-to-midfield kickoff, safely away from the touchline.
KICKOFF_RECEIVE_BACK_M = 1.8
KICKOFF_RECEIVE_SIDE_M = 0.8
KICKOFF_RECEIVER_TOL_M = 0.35
KICKOFF_LAYOFF_POWER = 1.5
KICKOFF_HANDOFF_S = 12.0

# Controlled progression fallback and defensive clearance.
PROGRESS_DISTANCE_M = 2.0
PROGRESS_CENTER_GAIN = 0.6
PROGRESS_POWER = 1.5
DEFENSE_CLEAR_POWER = 4.0

# Receiving estimates (not official touch confirmation).
RECEIVE_CONTROL_M = 0.55
RECEIVE_SETTLE_S = 0.25
