"""Exercise the pinned development environment without PX4 or ROS 2."""

import asyncio
import platform
import sqlite3
from contextlib import closing

import gymnasium as gym
import httpx
import numpy as np
import pybullet as bullet
import pybullet_data
import pytest
import torch
import uvicorn
from fastapi import FastAPI
from stable_baselines3 import PPO, SAC

SEED = 42


def test_python_torch_numpy():
    assert platform.python_version() == "3.11.18"
    assert torch.version.cuda is None
    assert not torch.cuda.is_available()

    data = np.array([2.0, 3.0], dtype=np.float32)
    tensor = torch.from_numpy(data).square()
    np.testing.assert_array_equal(tensor.numpy(), [4.0, 9.0])


def test_pybullet_direct():
    client = bullet.connect(bullet.DIRECT)
    assert client >= 0
    try:
        assert bullet.getConnectionInfo(physicsClientId=client)["connectionMethod"] == bullet.DIRECT
        assert bullet.isNumpyEnabled()
        bullet.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=client)
        bullet.setGravity(0, 0, -9.81, physicsClientId=client)
        body = bullet.loadURDF("sphere_small.urdf", [0, 0, 1], physicsClientId=client)
        for _ in range(10):
            bullet.stepSimulation(physicsClientId=client)
        position, _ = bullet.getBasePositionAndOrientation(body, physicsClientId=client)
        assert 0 < position[2] < 1
    finally:
        bullet.disconnect(client)


@pytest.mark.parametrize(
    ("algorithm", "settings"),
    [
        (PPO, {"n_steps": 16, "batch_size": 8, "n_epochs": 1}),
        (SAC, {"buffer_size": 64, "batch_size": 4, "learning_starts": 4}),
    ],
)
def test_train_save_and_resume(tmp_path, algorithm, settings):
    torch.set_num_threads(1)
    checkpoint = tmp_path / "model.zip"

    with gym.make("Pendulum-v1") as env:
        model = algorithm(
            "MlpPolicy",
            env,
            device="cpu",
            seed=SEED,
            policy_kwargs={"net_arch": [8]},
            **settings,
        )
        model.learn(total_timesteps=32)
        assert model.num_timesteps == 32
        observation, _ = env.reset(seed=SEED)
        action, _ = model.predict(observation, deterministic=True)
        assert env.action_space.contains(action)
        model.save(checkpoint)
        if isinstance(model, SAC):
            model.save_replay_buffer(tmp_path / "replay.pkl")

    with gym.make("Pendulum-v1") as env:
        restored = algorithm.load(checkpoint, env=env, device="cpu")
        restored_action, _ = restored.predict(observation, deterministic=True)
        np.testing.assert_array_equal(restored_action, action)
        if isinstance(restored, SAC):
            restored.load_replay_buffer(tmp_path / "replay.pkl")
            assert restored.replay_buffer.size() == 32
        restored.learn(total_timesteps=16, reset_num_timesteps=False)
        assert restored.num_timesteps == 48


def test_fastapi_uvicorn_sqlite(tmp_path):
    database = tmp_path / "smoke.sqlite3"
    with closing(sqlite3.connect(database)) as connection, connection:
        connection.execute("CREATE TABLE runs (seed INTEGER NOT NULL)")
        connection.execute("INSERT INTO runs (seed) VALUES (?)", (SEED,))

    app = FastAPI()

    @app.get("/health")
    def health():
        with closing(sqlite3.connect(database)) as connection:
            (seed,) = connection.execute("SELECT seed FROM runs").fetchone()
        return {"seed": seed}

    config = uvicorn.Config(app, interface="asgi3")
    config.load()
    assert config.loaded

    async def request_health():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.get("/health")

    response = asyncio.run(request_health())
    assert response.status_code == 200
    assert response.json() == {"seed": SEED}
    print(f"SQLite {sqlite3.sqlite_version}")
