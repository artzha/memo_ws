local workspace = assert(os.getenv("ROS_WORKSPACE"), "ROS_WORKSPACE must name the robot workspace")
dofile(workspace .. "/src/graph_navigation/config/navigation_spot.lua")

OSMPlannerParameters.osrm_file = workspace .. "/data/osrm/texas_foot_mld/texas-latest.osrm"
NavigationParameters.language_goal_topic = "/navagent/task"
NavigationParameters.waypoint_stop_and_go = true
NavigationParameters.waypoint_execution_timeout_s = 3.2
NavigationParameters.carrot_max_age_s = 60.0
WaypointPlannerParameters.action_name = "/navagent/motion_plan"
WaypointPlannerParameters.timeout_s = 60.0
