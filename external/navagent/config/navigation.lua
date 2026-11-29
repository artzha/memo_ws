-- Thin NavAgent override over Spot's stock MEMO configuration.
-- Preserves stock asynchronous continuous waypoint planning (carrot_sync = false)
-- over /memo/motion_plan (amrl_msgs/action/MemoMotionPlan) and /memo/task, while
-- widening timeouts for hosted VLM inference latency.
local workspace = assert(os.getenv("ROS_WORKSPACE"), "ROS_WORKSPACE must name the robot workspace")
dofile(workspace .. "/src/graph_navigation/config/navigation_spot.lua")

local timeout_s = tonumber(os.getenv("NAVAGENT_TIMEOUT_S")) or 60.0
OSMPlannerParameters.osrm_file = workspace .. "/data/osrm/texas_foot_mld/texas-latest.osrm"
NavigationParameters.carrot_max_age_s = timeout_s
WaypointPlannerParameters.timeout_s = timeout_s
