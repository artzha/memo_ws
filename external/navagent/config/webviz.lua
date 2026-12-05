-- Thin NavAgent WebViz config over stock src/webviz/config/webviz_config.lua.
-- Keeps all stock /memo/* topics unchanged while enabling the live Kinect RGB panel.
local workspace = assert(os.getenv("ROS_WORKSPACE"), "ROS_WORKSPACE must name the robot workspace")
dofile(workspace .. "/src/webviz/config/webviz_config.lua")

image_panels.left.topic = "/camera/rgb/image_raw/compressed"
image_panels.left.msg_type = "compressed"
