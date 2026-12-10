import glob
import os
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

experiments = ["baseline", "num_envs_128", "box_target_2", "robot_target_qpos_2", "box_target_zero"]

forbidden = []
results = [(print("\n" + "=" * 60), print("EXPERIMENT:", name), [(print(tag + ": " + str(values[-1].value) + " (step=" + str(values[-1].step) + ")")) for files in [glob.glob(os.path.join("logs", name, "events.out.tfevents.*"))] if files for acc in [EventAccumulator(files[0])] for _ in [acc.Reload()] for tag in sorted(acc.Tags().get("scalars", [])) for values in [acc.Scalars(tag)] if values]) for name in experiments]
