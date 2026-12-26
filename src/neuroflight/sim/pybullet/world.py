"""One Bullet client per local, fixed-step quadrotor simulation."""

from dataclasses import dataclass
from math import atan2, hypot

import numpy as np
import pybullet as bullet

from .airframe import Airframe, Vec3


Quaternion = tuple[float, float, float, float]
RotorValues = tuple[float, float, float, float]
IDENTITY = (0.0, 0.0, 0.0, 1.0)
ZERO = (0.0, 0.0, 0.0)


@dataclass(frozen=True, slots=True)
class Snapshot:
    """A detached copy of simulator state, in SI units and with XYZW attitude."""

    profile: str
    time_s: float
    step: int
    position_world: Vec3
    orientation_xyzw: Quaternion
    linear_velocity_world: Vec3
    angular_velocity_body: Vec3
    rotor_speeds_rad_s: RotorValues
    ground_contact: bool


def finite_vector(values, size: int, name: str) -> np.ndarray:
    try:
        vector = np.asarray(values)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain {size} finite numbers") from exc
    if vector.shape != (size,) or vector.dtype.kind not in "fiu" or not np.isfinite(vector).all():
        raise ValueError(f"{name} must contain {size} finite numbers")
    vector = vector.astype(np.float64, copy=False)
    if not np.isfinite(vector).all():
        raise ValueError(f"{name} must contain {size} finite numbers")
    return vector


def rotation(quaternion) -> np.ndarray:
    return np.asarray(bullet.getMatrixFromQuaternion(quaternion)).reshape(3, 3)


def principal_axes(inertia) -> tuple[np.ndarray, Quaternion]:
    """Return principal inertia and the orientation of its frame in body axes."""
    inertia = np.asarray(inertia)
    diagonal = np.diag(inertia)
    if np.allclose(inertia, np.diag(diagonal), rtol=0, atol=1e-12):
        return diagonal, IDENTITY

    diagonal, axes = np.linalg.eigh(inertia)
    if np.linalg.det(axes) < 0:
        axes[:, 0] *= -1
    horizontal = hypot(axes[0, 0], axes[1, 0])
    pitch = atan2(-axes[2, 0], horizontal)
    if horizontal > 1e-12:
        roll = atan2(axes[2, 1], axes[2, 2])
        yaw = atan2(axes[1, 0], axes[0, 0])
    else:
        roll = atan2(-axes[1, 2], axes[1, 1])
        yaw = 0.0
    return diagonal, bullet.getQuaternionFromEuler((roll, pitch, yaw))


class QuadrotorSimulation:
    """Four thrust targets drive an isolated Bullet rigid body in virtual space."""

    def __init__(self, airframe: Airframe, *, gui: bool = False, trim_thrusts: RotorValues | None = None):
        self.airframe = airframe
        self._gui = gui
        self._client = None
        self._step = 0
        self._kf = np.array([rotor.thrust_coefficient for rotor in airframe.rotors])
        self._max_speed = np.array([rotor.max_speed for rotor in airframe.rotors])
        self._max_thrust = self._kf * self._max_speed**2
        trim = (airframe.hover_thrust,) * 4 if trim_thrusts is None else trim_thrusts
        trim = finite_vector(trim, 4, "trim thrusts (N)")
        if np.any(trim < 0) or np.any(trim > self._max_thrust):
            raise ValueError("trim thrust outside the airframe limits")
        self._default_speeds = np.sqrt(trim / self._kf)
        tau_up = np.array([rotor.time_constant_up for rotor in airframe.rotors])
        tau_down = np.array([rotor.time_constant_down for rotor in airframe.rotors])
        self._weight_up = -np.expm1(-airframe.physics_dt / tau_up)
        self._weight_down = -np.expm1(-airframe.physics_dt / tau_down)
        self._rotor_offsets = np.array([rotor.position for rotor in airframe.rotors]) - airframe.com
        self._torque_per_newton = np.column_stack((
            self._rotor_offsets[:, 1],
            -self._rotor_offsets[:, 0],
            [rotor.yaw_sign * rotor.yaw_moment_per_thrust for rotor in airframe.rotors],
        ))
        self._diagonal, self._body_to_inertial_pose = principal_axes(airframe.inertia)
        _, self._inertial_to_body_pose = bullet.invertTransform(ZERO, self._body_to_inertial_pose)
        client = bullet.connect(bullet.GUI if gui else bullet.DIRECT)
        if client < 0:
            raise RuntimeError("could not open a local PyBullet client")
        self._client = client
        try:
            self.reset()
        except BaseException:
            self.close()
            raise

    @property
    def is_open(self) -> bool:
        return self._client is not None and bool(bullet.isConnected(self._client))

    @property
    def max_thrusts(self) -> RotorValues:
        return tuple(self._max_thrust.tolist())

    def _open_client(self) -> int:
        client = self._client
        if client is None or not bullet.isConnected(client):
            raise RuntimeError("PyBullet client is closed")
        return client

    def reset(
        self,
        *,
        position: Vec3 = (0.0, 0.0, 1.0),
        orientation: Quaternion = IDENTITY,
        rotor_speeds: RotorValues | None = None,
        linear_velocity_world: Vec3 = ZERO,
        angular_velocity_body: Vec3 = ZERO,
    ) -> Snapshot:
        client = self._open_client()
        position = finite_vector(position, 3, "position")
        orientation = finite_vector(orientation, 4, "orientation quaternion")
        largest = np.max(np.abs(orientation))
        if largest == 0:
            raise ValueError("orientation quaternion must be nonzero")
        orientation = orientation / largest
        orientation /= np.linalg.norm(orientation)
        linear_velocity = finite_vector(linear_velocity_world, 3, "world linear velocity")
        angular_velocity = finite_vector(angular_velocity_body, 3, "body angular velocity")
        if rotor_speeds is None:
            rotor_speeds = self._default_speeds
        speeds = finite_vector(rotor_speeds, 4, "rotor speeds")
        if np.any(speeds < 0) or np.any(speeds > self._max_speed):
            raise ValueError("rotor speed outside the airframe limits")

        bullet.resetSimulation(physicsClientId=client)
        bullet.setRealTimeSimulation(0, physicsClientId=client)
        bullet.setPhysicsEngineParameter(
            fixedTimeStep=self.airframe.physics_dt,
            deterministicOverlappingPairs=1,
            physicsClientId=client,
        )
        bullet.setGravity(0, 0, -self.airframe.gravity, physicsClientId=client)
        ground_shape = bullet.createCollisionShape(bullet.GEOM_PLANE, physicsClientId=client)
        ground_visual = -1
        if self._gui:
            ground_visual = bullet.createVisualShape(
                bullet.GEOM_BOX, halfExtents=(4, 4, 0.01),
                visualFramePosition=(0, 0, -0.01), rgbaColor=(0.72, 0.75, 0.78, 1),
                physicsClientId=client,
            )
        self._ground = bullet.createMultiBody(
            baseMass=0, baseCollisionShapeIndex=ground_shape, baseVisualShapeIndex=ground_visual,
            physicsClientId=client,
        )

        boxes = self.airframe.collisions
        half_extents = [tuple(length / 2 for length in box.size) for box in boxes]
        box_offsets = [tuple(np.asarray(box.position) - self.airframe.com) for box in boxes]
        box_orientations = [bullet.getQuaternionFromEuler(box.rpy) for box in boxes]
        shape = bullet.createCollisionShapeArray(
            shapeTypes=[bullet.GEOM_BOX] * len(boxes), halfExtents=half_extents,
            collisionFramePositions=box_offsets, collisionFrameOrientations=box_orientations,
            physicsClientId=client,
        )
        visual = -1
        if self._gui:
            visual = bullet.createVisualShapeArray(
                shapeTypes=[bullet.GEOM_BOX] * (len(boxes) + 4),
                halfExtents=half_extents + [(0.06, 0.014, 0.008)] * 4,
                visualFramePositions=box_offsets + self._rotor_offsets.tolist(),
                visualFrameOrientations=box_orientations + [IDENTITY] * 4,
                rgbaColors=[(0.14, 0.23, 0.32, 1)] * len(boxes)
                + [(0.96, 0.48, 0.17, 1), (0.32, 0.62, 0.91, 1)] * 2,
                physicsClientId=client,
            )
        self._body = bullet.createMultiBody(
            baseMass=self.airframe.mass, baseCollisionShapeIndex=shape, baseVisualShapeIndex=visual,
            basePosition=position, baseOrientation=orientation,
            baseInertialFrameOrientation=self._body_to_inertial_pose, physicsClientId=client,
        )
        bullet.changeDynamics(
            self._body, -1, localInertiaDiagonal=self._diagonal, linearDamping=0, angularDamping=0,
            physicsClientId=client,
        )
        if np.any(linear_velocity) or np.any(angular_velocity):
            bullet.resetBaseVelocity(
                self._body, linearVelocity=linear_velocity, angularVelocity=rotation(orientation) @ angular_velocity,
                physicsClientId=client,
            )
        self._speeds = speeds.copy()
        self._step = 0
        if self._gui:
            self._decorate_view(client)
        return self.snapshot()

    def _decorate_view(self, client: int) -> None:
        bullet.configureDebugVisualizer(bullet.COV_ENABLE_GUI, 0, physicsClientId=client)
        colors = ((0.87, 0.18, 0.17), (0.16, 0.59, 0.31), (0.14, 0.40, 0.83))
        for label, direction, color in zip("XYZ", np.eye(3), colors, strict=True):
            bullet.addUserDebugLine(ZERO, direction * 0.7, color, 3, physicsClientId=client)
            bullet.addUserDebugText(label, direction * 0.78, color, 1.1, physicsClientId=client)
            bullet.addUserDebugLine(
                ZERO, direction * 0.27, color, 2, parentObjectUniqueId=self._body,
                physicsClientId=client,
            )
        bullet.resetDebugVisualizerCamera(2.6, 36, -27, (0, 0, 0.75), physicsClientId=client)

    def _pose(self, client: int):
        position, inertial_orientation = bullet.getBasePositionAndOrientation(
            self._body, physicsClientId=client,
        )
        _, orientation = bullet.multiplyTransforms(
            ZERO, inertial_orientation, ZERO, self._inertial_to_body_pose,
        )
        if orientation[3] < 0:
            orientation = tuple(-value for value in orientation)
        return position, orientation

    def step(self, thrust_targets, *, substeps: int = 1) -> Snapshot:
        client = self._open_client()
        targets = finite_vector(thrust_targets, 4, "thrust targets (N)")
        if np.any(targets < 0) or np.any(targets > self._max_thrust):
            raise ValueError("thrust target outside the airframe limits")
        if type(substeps) is not int or substeps < 1:
            raise ValueError("substeps must be a positive integer")

        speeds = np.sqrt(targets / self._kf)
        for _ in range(substeps):
            weight = np.where(speeds > self._speeds, self._weight_up, self._weight_down)
            self._speeds += weight * (speeds - self._speeds)
            thrusts = self._kf * self._speeds**2
            position, orientation = self._pose(client)
            body_in_world = rotation(orientation)
            bullet.applyExternalForce(
                self._body, -1, body_in_world[:, 2] * thrusts.sum(), position,
                bullet.WORLD_FRAME, physicsClientId=client,
            )
            bullet.applyExternalTorque(
                self._body, -1, body_in_world @ (thrusts @ self._torque_per_newton),
                bullet.WORLD_FRAME, physicsClientId=client,
            )
            bullet.stepSimulation(physicsClientId=client)
            self._step += 1
        return self.snapshot()

    def snapshot(self) -> Snapshot:
        client = self._open_client()
        position, orientation = self._pose(client)
        linear, angular = bullet.getBaseVelocity(self._body, physicsClientId=client)
        angular_body = rotation(orientation).T @ angular
        state_values = (*position, *orientation, *linear, *angular_body, *self._speeds)
        if not np.isfinite(state_values).all():
            raise RuntimeError("PyBullet returned non-finite simulation state")
        return Snapshot(
            profile=self.airframe.name,
            time_s=self._step * self.airframe.physics_dt,
            step=self._step,
            position_world=tuple(position),
            orientation_xyzw=tuple(orientation),
            linear_velocity_world=tuple(linear),
            angular_velocity_body=tuple(angular_body.tolist()),
            rotor_speeds_rad_s=tuple(self._speeds.tolist()),
            ground_contact=bool(bullet.getContactPoints(self._body, self._ground, physicsClientId=client)),
        )

    def close(self) -> None:
        if self.is_open:
            bullet.disconnect(self._client)
        self._client = None

    def __enter__(self) -> "QuadrotorSimulation":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
