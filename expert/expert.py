"""Training-only physics expert adapted from so101-puzzle 5d84512."""

import math

import mujoco
import numpy as np

from sim import CUBES, FACE_NORMALS, JOINTS, YAW_TOLERANCE
from task import (
    CUBE_WIDTH,
    cell_xy,
    face_yaw,
    on_table,
    score,
    top_face,
    upright,
    yaw_error,
    yaw_of,
)

from .kinematics import CLOSED, OPEN, down_rotation, has_grasp, solve_ik

DOWN = math.pi / 2
STAGING = np.array((0.205, 0.0, 0.076))
STAGING_CARRY_TICKS = 21
STAGING_SETTLE_TICKS = 35
GRASP_OFFSET = np.array((0.008, 0.0, -0.00059))
TURN_END = np.array((0.328, 0.0, 0.087))
REGRASP_CENTER = np.array((0.2945, -0.002))
REGRASP_PITCH = math.radians(19)
REGRASP_WITHDRAWAL = 0.019
REGRASP_WITHDRAWAL_TICKS = 9
REGRASP_RISE_TICKS = 13
ROLL_ZERO = 0.048679471
INTEGRATION = mujoco.mjtState.mjSTATE_INTEGRATION


def get_state(sim):
    state = np.empty(mujoco.mj_stateSize(sim.model, INTEGRATION))
    mujoco.mj_getState(sim.model, sim.data, state, INTEGRATION)
    return state


def set_state(sim, state):
    mujoco.mj_setState(sim.model, sim.data, state, INTEGRATION)
    mujoco.mj_forward(sim.model, sim.data)


def smooth(ticks):
    for step in range(1, ticks + 1):
        fraction = step / ticks
        yield fraction**2 * (3 - 2 * fraction)


def regrasp_withdrawal(start, pitch, roll, radial):
    """Clear the fixed finger at constant height and tilt before lifting it."""
    clear = start - REGRASP_WITHDRAWAL * radial
    end = start - 0.025 * radial
    end[2] = 0.067
    for t in smooth(REGRASP_WITHDRAWAL_TICKS):
        yield start + t * (clear - start), None, pitch, roll
    for t in smooth(REGRASP_RISE_TICKS):
        yield clear + t * (end - clear), None, pitch + t * math.radians(13), roll


class ExpertFailure(Exception):
    pass


class PickupDisplacement(ExpertFailure):
    pass


class AssemblyExpert:
    def __init__(self, sim, goal, finished=(), hover_shift=0.0):
        self.sim, self.goal = sim, goal
        self.hover_shift = hover_shift
        self.withdrawals = []
        self.data = sim.data
        self.scratch = mujoco.MjData(sim.model)
        self.scratch.qpos[:] = self.data.qpos
        self.cube = self.data.body(CUBES[goal.cube])
        self.site = self.data.site("gripperframe")
        self.home = sim.model.key(0).ctrl.copy()
        self.commands = []
        self.staging_steps = []
        self.turns = []
        self.phase = "initial"
        self.pivot = self.data.joint("shoulder_pan").xanchor[:2].copy()
        self.azimuth = 1.40
        self.radial = np.array([math.cos(self.azimuth), math.sin(self.azimuth), 0.0])
        self.finished = tuple(finished)

    def sector(self, point):
        """Keep the regrasp away from the seam and the other cubes."""
        c, s = self.radial[:2]
        rotated = point.copy()
        rotated[:2] = self.pivot + np.array([[c, -s], [s, c]]) @ (point[:2] - self.pivot)
        return rotated

    @property
    def rotation(self):
        return self.site.xmat.reshape(3, 3)

    def ik(self, point, heading, opening, pitch=DOWN, roll=None, seed=None):
        if seed is None:
            seed = self.data.ctrl
        action = solve_ik(self.sim.model, self.scratch, point, heading, opening, seed, pitch=pitch, roll=roll)
        return action

    def step(self, action, check=None):
        self.commands.append(action.copy())
        self.sim.step(action, render=False)
        if check is not None and not check():
            raise ExpertFailure(f"{self.phase}: lost two-jaw contact")

    def hold(self, ticks, check=None):
        action = self.data.ctrl.copy()
        for _ in range(ticks):
            self.step(action, check)

    def joints(self, target, ticks, check=None):
        start = self.data.ctrl.copy()
        for blend in smooth(ticks):
            action = start + blend * (target - start)
            action[-1] = target[-1]
            self.step(action, check)

    def follow(self, poses, opening, check=None):
        for point, heading, pitch, roll in poses:
            action = self.ik(point, heading, opening, pitch, roll)
            if action is None or abs(action[4] - self.data.ctrl[4]) > math.pi:
                raise ExpertFailure(f"{self.phase}: unreachable waypoint {point.round(4)}")
            self.step(action, check)

    def line(self, point, heading, opening, ticks, *, pitch=DOWN, roll=None, check=None):
        start = self.site.xpos.copy()
        self.follow(
            ((start + t * (point - start), heading, pitch, roll) for t in smooth(ticks)), opening, check
        )

    def grasped(self):
        return has_grasp(self.sim, self.cube)

    def disturbance(self, nominal, mode, direction):
        """Generate an empty grasp or a dropped, displaced part and retreat."""
        self.phase = "disturbance"
        origin = self.cube.xpos.copy()
        if mode == "miss":
            for action in nominal[:30]:
                self.step(action)
            close = self.data.ctrl.copy()
            close[-1] = CLOSED
            self.step(close)
            self.hold(12)
            if self.grasped():
                raise ExpertFailure("unexpected contact during empty grasp")
        elif mode == "drop":
            for action in nominal[:79]:
                self.step(action)
            if not self.grasped():
                raise ExpertFailure("early loss of contact")
            moved = self.data.ctrl.copy()
            moved[0] += 0.045 * direction
            self.joints(moved, 12, self.grasped)
        else:
            raise ValueError(mode)
        opened = self.data.ctrl.copy()
        opened[-1] = OPEN
        self.step(opened)
        self.hold(12)
        self.joints(nominal[29], 16)
        self.joints(self.home, 36)
        self.hold(10)
        displacement = np.linalg.norm(self.cube.xpos[:2] - origin[:2])
        if mode == "drop" and displacement < 0.003:
            raise ExpertFailure("drop did not displace the cube")
        return np.stack(self.commands), float(displacement)

    def pickup(self, face, next_face=None, *, finish=False):
        self.phase = "pickup"
        yaw = face_yaw(self.cube, face)
        initial = self.cube.xpos.copy()
        normal_heading = None
        if next_face is not None:
            normal_heading = yaw_of(self.cube.xmat.reshape(3, 3) @ FACE_NORMALS[next_face])
        choices = []
        for quarter in (0, 1, -1, 2):
            heading = yaw + quarter * DOWN
            for trim in (0, -6, 6, -12, 12):
                pitch = DOWN + math.radians(trim)
                pick = initial - down_rotation(heading) @ GRASP_OFFSET
                grip = self.ik(pick, heading, OPEN, pitch)
                if grip is None:
                    continue
                rotation = self.scratch.site("gripperframe").xmat.reshape(3, 3).copy()
                pick = initial - rotation @ GRASP_OFFSET
                grip = self.ik(pick, heading, OPEN, pitch, seed=grip)
                if grip is None:
                    continue
                staged = self.ik(STAGING, None, CLOSED, roll=grip[4], seed=grip)
                if staged is None:
                    continue
                if normal_heading is None:
                    turned = self.ik(STAGING, self.goal.yaw + quarter * DOWN, CLOSED, seed=staged)
                else:
                    roll = math.remainder(heading - normal_heading + ROLL_ZERO, math.tau)
                    turned = self.ik(STAGING, None, CLOSED, roll=roll, seed=staged)
                if turned is None:
                    continue
                for height in (0.070, 0.063, 0.054, 0.048, 0.042, 0.038, 0.033):
                    ray = rotation[:, 0]
                    hover = pick + (max(pick[2] + 0.004, height) - pick[2]) / ray[2] * ray
                    hover[:2] += self.hover_shift * rotation[:2, 1]
                    above = self.ik(hover, heading, OPEN, pitch, seed=grip)
                    if above is not None:
                        cost = abs(grip[4]) + 0.3 * abs(turned[4] - staged[4]) + abs(trim) / 2
                        if normal_heading is None:
                            cost += 10 * (quarter != 0)
                        if normal_heading is not None:
                            cost += 9 * (turned[4] > 0.3) + 5 * (abs(turned[4]) <= 0.3)
                        choices.append((cost, grip, above, staged))
                        break
        if not choices:
            raise ExpertFailure("pickup: no continuous top-down solution")
        state = get_state(self.sim)
        start = len(self.commands)
        staging_start = len(self.staging_steps)
        turn_start = len(self.turns)
        withdrawal_start = len(self.withdrawals)
        failures = []
        candidates = sorted(choices, key=lambda value: value[0])
        for max_displacement, extra_height in ((0.002, 0.0), (0.005, 0.0), (0.005, 0.002)):
            displaced = []
            for candidate in candidates:
                _, grip, above, staged = candidate
                try:
                    if extra_height:
                        self.scratch.qpos[: len(JOINTS)] = grip
                        mujoco.mj_kinematics(self.sim.model, self.scratch)
                        point = self.scratch.site("gripperframe").xpos.copy()
                        point[2] += extra_height
                        grip = self.ik(
                            point, None, OPEN, pitch=float(grip[1:4].sum()), roll=grip[4], seed=grip
                        )
                        if grip is None:
                            raise ExpertFailure("pickup: raised grasp pose is unreachable")
                    self.execute_pickup(initial, grip, above, staged, max_displacement)
                    if next_face is not None:
                        self.flip(next_face)
                    if finish:
                        self.place()
                        result = score(self.sim, self.goal)
                        if not result["success"]:
                            raise ExpertFailure(
                                f"place: {result['center_error_mm']:.2f} mm, "
                                f"{result['yaw_error_deg']:.2f} degrees yaw"
                            )
                except ExpertFailure as exc:
                    if isinstance(exc, PickupDisplacement):
                        displaced.append(candidate)
                    failures.append(str(exc))
                    set_state(self.sim, state)
                    del self.commands[start:]
                    del self.staging_steps[staging_start:]
                    del self.turns[turn_start:]
                    del self.withdrawals[withdrawal_start:]
                else:
                    return
            candidates = displaced
        raise ExpertFailure("; ".join(failures))

    def execute_pickup(self, initial, grip, above, staged, max_displacement):
        self.phase = "pickup"
        self.joints(above, 30)
        self.joints(grip, 18)
        self.hold(5)
        if np.linalg.norm(self.cube.xpos - initial) > max_displacement:
            raise PickupDisplacement("pickup: open jaws displaced cube")
        close = self.data.ctrl.copy()
        close[-1] = CLOSED
        self.step(close)
        self.hold(15)
        if not self.grasped():
            raise ExpertFailure("pickup: cube not seated in jaws")
        self.phase = "lift"
        above[-1] = CLOSED
        self.joints(above, 22, check=self.grasped)
        self.phase = "stage"
        raised = staged.copy()
        raised[0] = above[0]
        self.joints(raised, STAGING_CARRY_TICKS, check=self.grasped)
        self.joints(staged, 24, check=self.grasped)
        self.hold(STAGING_SETTLE_TICKS, self.grasped)
        if on_table(self.sim, self.cube) or np.linalg.norm(self.site.xpos - STAGING) > 0.003:
            raise ExpertFailure("stage: held wrist did not reach staging point")
        self.staging_steps.append(len(self.commands))

    def flip(self, face):
        self.phase = "align_side"
        away = self.data.ctrl.copy()
        away[0] -= self.azimuth
        self.joints(away, 31, self.grasped)
        self.hold(7, self.grasped)
        stage = self.sector(STAGING)
        end = self.sector(TURN_END)
        normal = self.cube.xmat.reshape(3, 3) @ FACE_NORMALS[face]
        local = self.rotation.T @ normal
        # At zero wrist pitch the robot can roll this local normal up to +Z.
        roll = math.remainder(math.atan2(-local[1], local[2]) + ROLL_ZERO, math.tau)
        pitch = -math.asin(float(np.clip(local[0], -1, 1)))
        start_roll = self.data.ctrl[4]
        align_pitch = DOWN if abs(pitch) <= math.radians(4) else DOWN + pitch
        self.follow(
            (
                (stage, None, DOWN + t * (align_pitch - DOWN), start_roll + t * (roll - start_roll))
                for t in smooth(28)
            ),
            CLOSED,
            self.grasped,
        )
        self.hold(7, self.grasped)
        self.phase = "tilt"
        start_ray = self.rotation[:, 0].copy()
        self.follow(
            (
                (
                    stage + t * (end - stage) + (0, 0, 0.050 * math.sin(math.pi * t)),
                    None,
                    align_pitch + t * (pitch - align_pitch),
                    roll,
                )
                for t in smooth(36)
            ),
            CLOSED,
            self.grasped,
        )
        self.hold(7, self.grasped)
        angle = math.degrees(math.acos(float(np.clip(start_ray @ self.rotation[:, 0], -1, 1))))
        if abs(angle - 90) > 5 or not upright(self.cube, face):
            raise ExpertFailure(f"tilt: {angle:.1f} degrees, face {top_face(self.cube)} instead of {face}")
        self.turns.append({"face": face, "step": len(self.commands), "angle_deg": angle})
        self.phase = "rest_after_tilt"
        # Bring the fingertips up slightly so the cube can land where a top-down wrist can reach.
        start = self.site.xpos.copy()
        # When the camera is below the horizontal wrist, raise the camera before setting down.
        rest_pitch = math.radians(38) if roll > 0.3 else REGRASP_PITCH
        target = self.sector(np.array((0.295, 0.0, 0.063)))
        self.follow(
            (
                (start + t * (target - start), None, pitch + t * (rest_pitch - pitch), roll)
                for t in smooth(24)
            ),
            CLOSED,
            self.grasped,
        )
        self.hold(6, self.grasped)
        self.set_down(self.sector(REGRASP_CENTER), rest_pitch, roll)
        if not upright(self.cube, face):
            raise ExpertFailure(f"rest_after_tilt: cube rolled to face {top_face(self.cube)}")

    def set_down(self, xy, pitch, roll):
        offset = self.cube.xpos - self.site.xpos
        half_height = CUBE_WIDTH / 2 * np.abs(self.cube.xmat.reshape(3, 3)[2]).sum()
        gap = 0.003 if roll > 0.3 else -0.0003
        destination = np.array((*xy, half_height + gap)) - offset
        self.line(destination, None, CLOSED, 23, pitch=pitch, roll=roll)
        self.hold(14)
        self.release_for_regrasp(pitch, roll)

    def release_for_regrasp(self, pitch, roll):
        face = self.turns[-1]["face"]
        yaw = face_yaw(self.cube, face)
        begin = len(self.commands)
        max_yaw_error = 0.0

        def preserve_picture():
            nonlocal max_yaw_error
            error = yaw_error(face_yaw(self.cube, face), yaw)
            max_yaw_error = max(max_yaw_error, error)
            if top_face(self.cube) != face or error > YAW_TOLERANCE:
                raise ExpertFailure(f"withdrawal: face {face} or its heading was lost")
            return True

        released = self.data.ctrl.copy()
        released[-1] = OPEN
        self.step(released, preserve_picture)
        self.hold(11, preserve_picture)
        self.follow(
            regrasp_withdrawal(self.site.xpos.copy(), pitch, roll, self.radial), OPEN, preserve_picture
        )
        self.hold(8, preserve_picture)
        if not upright(self.cube, face) or not on_table(self.sim, self.cube):
            raise ExpertFailure(f"withdrawal: face {face} did not settle on the table")
        self.withdrawals.append(
            {
                "start_step": begin,
                "end_step": len(self.commands),
                "face": face,
                "yaw_rad": float(yaw),
                "max_yaw_error_deg": math.degrees(max_yaw_error),
            }
        )

    def place(self):
        self.phase = "picture_yaw"
        heading = yaw_of(self.rotation[:, 2])
        turn = math.remainder(self.goal.yaw - face_yaw(self.cube, self.goal.face), math.tau)
        offset = self.rotation.T @ (self.cube.xpos - self.site.xpos)
        center = self.cube.xpos.copy()
        end_heading = heading + turn
        endpoint = self.ik(center - down_rotation(end_heading) @ offset, end_heading, CLOSED)
        if endpoint is None:
            raise ExpertFailure("picture_yaw: unreachable target heading")
        turn += math.tau * round((endpoint[4] - self.data.ctrl[4] - turn) / math.tau)
        self.follow(
            (
                (center - down_rotation(heading + t * turn) @ offset, heading + t * turn, DOWN, None)
                for t in smooth(34)
            ),
            CLOSED,
            self.grasped,
        )
        self.hold(8, self.grasped)
        heading += turn
        self.phase = "place"
        position = cell_xy(self.sim, self.goal.cell)
        # Find a release above the rim by rolling out full physics. Only
        # accepted continuous actions are recorded, never a state correction.
        state, begin = get_state(self.sim), len(self.commands)
        shift = 0.00045 * np.sign(position - (0.240, 0.0))
        for trial in range(5):
            if trial:
                set_state(self.sim, state)
                del self.commands[begin:]
            above = np.array((*position, 0.077)) - down_rotation(heading) @ offset
            above[:2] += shift
            above[2] = 0.075
            start = self.site.xpos.copy()
            self.follow(
                (
                    (
                        start + t * (above - start) + (0.0, 0.0, 0.009 * math.sin(math.pi * t)),
                        heading,
                        DOWN - 0.042 * t,
                        None,
                    )
                    for t in smooth(36)
                ),
                CLOSED,
                self.grasped,
            )
            self.hold(14, self.grasped)
            opening = self.data.ctrl.copy()
            for a in range(12):
                opening[-1] = 0.285 + 0.022 * a if a < 10 else OPEN
                self.step(opening)
            self.hold(18)
            delta = position - self.cube.xpos[:2]
            err = math.remainder(self.goal.yaw - face_yaw(self.cube, self.goal.face), math.tau)
            if score(self.sim, self.goal)["success"] and all(
                score(self.sim, g)["success"] for g in self.finished
            ):
                self.phase = "home"
                self.joints(self.home, 36)
                self.hold(10)
                if all(score(self.sim, g)["success"] for g in self.finished):
                    return
            if np.linalg.norm(delta) > 0.015 or abs(err) > 0.25:
                break
            shift += 0.9 * delta
            heading += 0.8 * err
        raise ExpertFailure(f"release: {delta.round(4)} yaw {err:.3f}")

    def run(self):
        face = top_face(self.cube)
        goal_face = self.goal.face
        if FACE_NORMALS[face] @ FACE_NORMALS[goal_face] == -1:
            # Use the adjacent face nearest the front, then regrasp the exposed top.
            world_normals = FACE_NORMALS @ self.cube.xmat.reshape(3, 3).T
            intermediate = int(np.argmax(world_normals[:, 0]))
            self.pickup(face, intermediate)
            face = intermediate
        if face != goal_face:
            self.pickup(face, goal_face)
        self.pickup(goal_face, finish=True)
        return np.stack(self.commands)
