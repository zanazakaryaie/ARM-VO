cmake_minimum_required(VERSION 3.20)
project(armvo_example LANGUAGES CXX)

find_package(ament_cmake REQUIRED)
find_package(armvo REQUIRED CONFIG)
find_package(cv_bridge REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)

add_executable(armvo_node src/armvo_node.cpp)
target_link_libraries(armvo_node PRIVATE armvo::ArmVO cv_bridge::cv_bridge
    rclcpp::rclcpp ${geometry_msgs_TARGETS} ${sensor_msgs_TARGETS})

install(TARGETS armvo_node DESTINATION lib/${PROJECT_NAME})
install(PROGRAMS scripts/kitti_image_publisher.py
    DESTINATION lib/${PROJECT_NAME} RENAME kitti_image_publisher)
install(DIRECTORY launch DESTINATION share/${PROJECT_NAME})
install(FILES ../../cli/KITTI_configs/rectified/Seq00-02.yaml
    DESTINATION share/${PROJECT_NAME}/config)

ament_package()
