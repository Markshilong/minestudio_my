from minestudio.simulator import MinecraftSim
from minestudio.simulator.callbacks import PlayCallback

sim = MinecraftSim(
    action_type="env",
    callbacks=[
        PlayCallback()
    ]
)

obs, info = sim.reset()
terminated = False

while not terminated:
    action = None
    step_result = sim.step(action)

    if len(step_result) == 4:
        # 旧版 Gym API
        obs, reward, terminated, info = step_result
    else:
        # 新版 Gym / Gymnasium API
        obs, reward, terminated, truncated, info = step_result
        terminated = terminated or truncated

sim.close()
