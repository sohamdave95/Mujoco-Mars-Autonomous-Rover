import mujoco
import mujoco.viewer
import numpy as np

model = mujoco.MjModel.from_xml_path("simulation.xml")
data = mujoco.MjData(model)

# Waypoint target: [x, y]
target_pos = np.array([19.0, -19.0]) 

def get_heading_error(data, target):
    # Current position
    current_pos = data.body('chassis').xpos[:2]
    
    # Calculate yaw (heading) from quaternion
    q = data.body('chassis').xquat
    yaw = np.arctan2(2*(q[0]*q[3] + q[1]*q[2]), 1 - 2*(q[2]**2 + q[3]**2))
    
    # Angle to waypoint
    target_angle = np.arctan2(target[1] - current_pos[1], target[0] - current_pos[0])
    
    # Error normalization
    error = (target_angle - yaw + np.pi) % (2 * np.pi) - np.pi
    return error, np.linalg.norm(target[:2] - current_pos[:2])

with mujoco.viewer.launch_passive(model, data) as viewer:
    viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = 1
    
    while viewer.is_running():
        # 1. Get current distance
        angle_error, distance = get_heading_error(data, target_pos)

        # 2. State Check
       
        # NORMAL DRIVING LOGIC
        speed_modifier = np.clip(distance, 0, 1.0)
        base_drive = 0.7 * speed_modifier
        steer = np.clip(angle_error * 0.5, -0.4, 0.4)
            
        # Apply to motors
        data.ctrl[0] = base_drive - steer # Left
        data.ctrl[2] = base_drive - steer 
        data.ctrl[1] = base_drive + steer # Right
        data.ctrl[3] = base_drive + steer
        mujoco.mj_step(model, data)
        viewer.sync()