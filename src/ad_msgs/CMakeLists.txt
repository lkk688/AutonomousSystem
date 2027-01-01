cmake_minimum_required(VERSION 3.10)
project(ad_msgs)

find_package(ament_cmake REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/Control.msg"
  "msg/EgoSensors.msg"
  "msg/Plan.msg"
  "msg/Route.msg"
  "msg/TrackedObject.msg"
  "msg/TrackedObjects.msg"
  "msg/TrafficLight.msg"
  "msg/TrafficLights.msg"
  DEPENDENCIES geometry_msgs std_msgs
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
