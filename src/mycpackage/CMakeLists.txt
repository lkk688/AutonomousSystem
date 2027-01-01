cmake_minimum_required(VERSION 3.10)
project(mycpackage)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
# uncomment the following section in order to fill in
# further dependencies manually.
# find_package(<dependency> REQUIRED)
find_package(rclcpp REQUIRED)#new add
find_package(std_msgs REQUIRED)#new add
find_package(my_interfaces REQUIRED) #new add for custom msg    

add_executable(mycnode src/mycnode.cpp)#map node name to source code
target_link_libraries(mycnode PUBLIC rclcpp::rclcpp ${std_msgs_TARGETS} ${my_interfaces_TARGETS})#new add

#add for subscriber node
add_executable(listener src/mysubscribenode.cpp)
target_link_libraries(listener PUBLIC rclcpp::rclcpp ${std_msgs_TARGETS} ${my_interfaces_TARGETS})

target_include_directories(mycnode PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_compile_features(mycnode PUBLIC c_std_99 cxx_std_17)  # Require C99 and C++17

install(TARGETS mycnode
  listener
  DESTINATION lib/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  # the following line skips the linter which checks for copyrights
  # comment the line when a copyright and license is added to all source files
  set(ament_cmake_copyright_FOUND TRUE)
  # the following line skips cpplint (only works in a git repo)
  # comment the line when this package is in a git repo and when
  # a copyright and license is added to all source files
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
