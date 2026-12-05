-- Thin NavAgent override over Spot's stock MEMO configuration.
-- Uses stock graph_navigation untouched over /memo/motion_plan; replan gating
-- (end-of-plan + standstill + idle suppression) lives in external/navagent's
-- replan_gate node.
local workspace = assert(os.getenv("ROS_WORKSPACE"), "ROS_WORKSPACE must name the robot workspace")
dofile(workspace .. "/src/graph_navigation/config/navigation_spot.lua")

local timeout_s = tonumber(os.getenv("NAVAGENT_TIMEOUT_S")) or 60.0
OSMPlannerParameters.osrm_file = workspace .. "/data/osrm/texas_foot_mld/texas-latest.osrm"
NavigationParameters.carrot_reach_dist = 0.4
NavigationParameters.carrot_max_age_s = 30.0
WaypointPlannerParameters.timeout_s = timeout_s
