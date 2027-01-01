# ROS 2 basics: packages, messages, parameters

How the small example packages in `src/` were made: `mycpackage` and `mypypackage` (publisher and subscriber in C++ and
Python), `my_interfaces` (own messages) and `cpp_parameters`. They build with ROS 2 Jazzy and Lyrical. Install ROS 2
as described in the [main README](../README.md#installation) first. `/myROS2` in the examples is the root of this
repository.

```bash
colcon build --packages-select my_interfaces mycpackage cpp_parameters mypypackage
source install/setup.bash
ros2 launch mypypackage mypypackage_launch.py
```

## Create own ROS2 package
create ROS2 package (under src folder)
```bash
/myROS2/src$ ros2 pkg create --build-type ament_cmake --node-name mycnode mycpackage
/myROS2/src$ ls ./mycpackage/
CMakeLists.txt	include  package.xml  src
```
package.xml file containing meta information about the package; CMakeLists.txt file that describes how to build the code within the package

Add publish source code into [mycnode.cpp](../src/mycpackage/src/mycnode.cpp); subscribe code into [mysubscribenode.cpp](../src/mycpackage/src/mysubscribenode.cpp). Add the required packages into package.xml
```bash
  <depend>rclcpp</depend>
  <depend>std_msgs</depend>
```
Add the following things into CMakeLists.txt, one for publisher Node "mycnode", another for subscriber Node "listener":
```bash
find_package(rclcpp REQUIRED)#new add
find_package(std_msgs REQUIRED)#new add
add_executable(mycnode src/mycnode.cpp)#map node name to source code
target_link_libraries(mycnode PUBLIC rclcpp::rclcpp ${std_msgs_TARGETS})#new add

#add for subscriber node
add_executable(listener src/mysubscribenode.cpp)
target_link_libraries(listener PUBLIC rclcpp::rclcpp ${std_msgs_TARGETS})
```
In the "install" section of the CMakeLists.txt, add node names:
```bash
install(TARGETS mycnode
  listener
  DESTINATION lib/${PROJECT_NAME})
```

To build only the my_package package next time, you can run: 
```bash
colcon build --packages-select mycpackage
```

To use your new package and executable, first open a new terminal and source your main ROS 2 installation: source /opt/ros/jazzy/setup.bash. Then, from inside the ros2_ws directory, run the following command to source your workspace: 
```bash
. install/local_setup.bash
```

To run the executable you created using the --node-name argument during package creation, enter the command:
```bash
/myROS2$ ros2 run mycpackage mycnode
[INFO] [1665902187.007343170] [minimal_publisher]: Publishing: 'Hello, world! 0'
[INFO] [1665902187.507230210] [minimal_publisher]: Publishing: 'Hello, world! 1'
[INFO] [1665902188.007271423] [minimal_publisher]: Publishing: 'Hello, world! 2'
......
```
Open another terminal, open the subscriber
```bash
/myROS2$ ros2 run mycpackage listener
[INFO] [1665902999.743708062] [minimal_subscriber]: I heard: 'Hello, world! 0'
[INFO] [1665903000.243223400] [minimal_subscriber]: I heard: 'Hello, world! 1'
[INFO] [1665903000.743567144] [minimal_subscriber]: I heard: 'Hello, world! 2'
```

Add msp folder
```bash
/myROS2/src/mycpackage$ mkdir msg
```

## Create a new Python Package
Navigate into src folder, and run the package creation command:
```bash
/myROS2/src$ ros2 pkg create --build-type ament_python mypypackage
```
Write the source code [publisher_function.py](../src/mypypackage/mypypackage/publisher_function.py), add dependency packages into "package.xml"
```bash
<exec_depend>rclpy</exec_depend>
<exec_depend>std_msgs</exec_depend>
```
Write the source code [subscriber_function.py](../src/mypypackage/mypypackage/subscriber_function.py)

Add an entry point: open the setup.py file, add the following line within the console_scripts brackets
```bash
entry_points={
        'console_scripts': [
            'talker = mypypackage.publisher_function:main',
            'listener = mypypackage.subscriber_function:main',
        ],
    },
```
Build and run:
```bash
/myROS2$ rosdep install -i --from-path src --rosdistro jazzy -y
/myROS2$ colcon build --packages-select mypypackage
/myROS2$. install/local_setup.bash
```
Run the talker and listener nodes:
```bash
/myROS2$ ros2 run mypypackage talker

/myROS2$ ros2 run mypypackage listener
```

Create a launch file under launch folder and start two nodes:
```bash
myROS2$ ros2 launch mypypackage mypypackage_launch.py
[INFO] [launch]: All log files can be found below ~/.ros/log/...
[INFO] [launch]: Default logging verbosity is set to INFO
[INFO] [talker-1]: process started with pid [15175]
[INFO] [listener-2]: process started with pid [15177]
[talker-1] [INFO] [1666941127.499735742] [talker]: Publishing: "Hello World: 0"
[listener-2] [INFO] [1666941127.500181698] [listener]: I heard: "Hello World: 0"
[listener-2] [INFO] [1666941127.965901235] [listener]: I heard: "Hello World: 1"
[talker-1] [INFO] [1666941127.966705914] [talker]: Publishing: "Hello World: 1"
```

## Creating custom msg and srv files
Create a new package for the new custom msg, this package is seperate from other packages
```bash
/myROS2/src$ ros2 pkg create --build-type ament_cmake my_interfaces
```
Create folder of msg and srv, add msg files and srv files. Add "rosidl_generate_interfaces" into CmakeLists.txt
```bash
find_package(geometry_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)
rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/Num.msg"
  "msg/Sphere.msg"
  "srv/AddThreeInts.srv"
  DEPENDENCIES geometry_msgs # Add packages that above messages depend on, in this case geometry_msgs for Sphere.msg
)
```
Add the following lines to package.xml
```bash
  <depend>geometry_msgs</depend>
  <build_depend>rosidl_default_generators</build_depend>
  <exec_depend>rosidl_default_runtime</exec_depend>
  <member_of_group>rosidl_interface_packages</member_of_group>
```

Build the package, Now the interfaces will be discoverable by other ROS 2 packages.
```bash
colcon build --packages-select my_interfaces
. install/setup.bash
ros2 interface show my_interfaces/msg/Num
ros2 interface show my_interfaces/msg/Sphere
```

To access the custom msg, ref the newly created my_interfaces package in mycpackage. 

## Add Parameters
Create a new package
```bash
/myROS2/src$ ros2 pkg create --build-type ament_cmake cpp_parameters --dependencies rclcpp
```
Your terminal will return a message verifying the creation of your package cpp_parameters and all its necessary files and folders. The --dependencies argument will automatically add the necessary dependency lines to package.xml and CMakeLists.txt.

Create the cpp source file: cpp_parameters_node.cpp

Add following to the CMakeLists.txt
```bash
add_executable(minimal_param_node src/cpp_parameters_node.cpp)
target_link_libraries(minimal_param_node rclcpp::rclcpp)

install(TARGETS
  minimal_param_node
  DESTINATION lib/${PROJECT_NAME}
)
```

Build and run
```bash
rosdep install -i --from-path src --rosdistro jazzy -y
colcon build --packages-select cpp_parameters
. install/setup.bash
ros2 run cpp_parameters minimal_param_node
```

Once you run the node, you can then see the type and description in another terminal
```bash
/myROS2$ ros2 param describe /minimal_param_node my_parameter
Parameter name: my_parameter
  Type: string
  Description: This parameter is mine!
  Constraints:

/myROS2$ ros2 param list
/minimal_param_node:
  my_parameter
  qos_overrides./parameter_events.publisher.depth
  qos_overrides./parameter_events.publisher.durability
  qos_overrides./parameter_events.publisher.history
  qos_overrides./parameter_events.publisher.reliability
  use_sim_time
```
You can also change the custom parameter:
```bash
myROS2$ ros2 param set /minimal_param_node my_parameter earth
Set parameter successful
```

Create a "launch" folder and create a new file called cpp_parameters_launch.py. Add the following into CMakeLists.txt
```bash
install(
  DIRECTORY launch
  DESTINATION share/${PROJECT_NAME}
)
```

Run the node using the launch file:
```bash
ros2 launch cpp_parameters cpp_parameters_launch.py
```
