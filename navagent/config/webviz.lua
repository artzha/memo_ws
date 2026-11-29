local workspace = assert(os.getenv("ROS_WORKSPACE"), "ROS_WORKSPACE must name the robot workspace")
dofile(workspace .. "/src/webviz/config/webviz_config.lua")

gps.navagent_route_service = "/graphNavGPSWithTask"
for key, topic in pairs(memo) do
  memo[key] = topic:gsub("^/memo/", "/navagent/")
end
for i, topic in ipairs(sensor_health.topics) do
  if topic:match("^/memo/") then
    sensor_health.topics[i] = topic:gsub("^/memo/", "/navagent/")
    sensor_health.names[i] = sensor_health.names[i]:gsub("Memo", "NavAgent")
  end
end
