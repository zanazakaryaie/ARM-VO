set(ARMVO_PRIVATE_TEST_INCLUDE_DIR "${PROJECT_SOURCE_DIR}/lib/src")
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")

add_executable(test_load_config test_load_config.cpp)
target_link_libraries(test_load_config PRIVATE Catch2::Catch2WithMain ArmVO)
catch_discover_tests(test_load_config)

add_executable(test_arm_vo test_arm_vo.cpp)
target_link_libraries(test_arm_vo PRIVATE Catch2::Catch2WithMain ArmVO opencv_imgproc)
catch_discover_tests(test_arm_vo)

add_executable(test_keypoint_detector test_keypoint_detector.cpp)
target_include_directories(test_keypoint_detector PRIVATE ${ARMVO_PRIVATE_TEST_INCLUDE_DIR})
target_link_libraries(test_keypoint_detector PRIVATE Catch2::Catch2WithMain ArmVO opencv_features2d opencv_imgproc)
catch_discover_tests(test_keypoint_detector)

add_executable(test_keypoint_sampler test_keypoint_sampler.cpp)
target_include_directories(test_keypoint_sampler PRIVATE ${ARMVO_PRIVATE_TEST_INCLUDE_DIR})
target_link_libraries(test_keypoint_sampler PRIVATE Catch2::Catch2WithMain ArmVO)
catch_discover_tests(test_keypoint_sampler)

add_executable(test_keypoint_tracker test_keypoint_tracker.cpp)
target_include_directories(test_keypoint_tracker PRIVATE ${ARMVO_PRIVATE_TEST_INCLUDE_DIR})
target_link_libraries(test_keypoint_tracker PRIVATE Catch2::Catch2WithMain ArmVO opencv_imgproc)
catch_discover_tests(test_keypoint_tracker)

if(ENABLE_LOOP_CLOSURE)
    add_executable(test_loop_detector test_loop_detector.cpp)
    target_include_directories(test_loop_detector PRIVATE ${ARMVO_PRIVATE_TEST_INCLUDE_DIR})
    target_link_libraries(test_loop_detector PRIVATE Catch2::Catch2WithMain ArmVO)
    catch_discover_tests(test_loop_detector)

    add_executable(test_loop_pose_estimator test_loop_pose_estimator.cpp)
    target_include_directories(test_loop_pose_estimator PRIVATE ${ARMVO_PRIVATE_TEST_INCLUDE_DIR})
    target_link_libraries(test_loop_pose_estimator PRIVATE Catch2::Catch2WithMain ArmVO opencv_calib3d)
    catch_discover_tests(test_loop_pose_estimator)

    add_executable(test_backend test_backend.cpp)
    target_include_directories(test_backend PRIVATE ${ARMVO_PRIVATE_TEST_INCLUDE_DIR})
    target_link_libraries(test_backend PRIVATE Catch2::Catch2WithMain ArmVO Threads::Threads)
    catch_discover_tests(test_backend PROPERTIES TIMEOUT 30)

    add_executable(test_pose_graph_optimizer test_pose_graph_optimizer.cpp)
    target_include_directories(test_pose_graph_optimizer PRIVATE ${ARMVO_PRIVATE_TEST_INCLUDE_DIR})
    target_link_libraries(test_pose_graph_optimizer PRIVATE Catch2::Catch2WithMain ArmVO)
    target_compile_definitions(test_pose_graph_optimizer PRIVATE
        POSE_GRAPH_REFERENCE="${CMAKE_CURRENT_SOURCE_DIR}/data/pose_graph_reference.json")
    catch_discover_tests(test_pose_graph_optimizer)
endif()

add_executable(test_geometry test_geometry.cpp)
target_include_directories(test_geometry PRIVATE ${ARMVO_PRIVATE_TEST_INCLUDE_DIR})
target_link_libraries(test_geometry PRIVATE Catch2::Catch2WithMain ArmVO opencv_calib3d opencv_imgproc)
catch_discover_tests(test_geometry)

add_executable(test_road_plane_scale_estimator test_road_plane_scale_estimator.cpp)
target_include_directories(test_road_plane_scale_estimator PRIVATE ${ARMVO_PRIVATE_TEST_INCLUDE_DIR})
target_link_libraries(test_road_plane_scale_estimator PRIVATE Catch2::Catch2WithMain ArmVO opencv_calib3d opencv_imgproc)
catch_discover_tests(test_road_plane_scale_estimator)

add_executable(test_scale_fusion test_scale_fusion.cpp)
target_include_directories(test_scale_fusion PRIVATE ${ARMVO_PRIVATE_TEST_INCLUDE_DIR})
target_link_libraries(test_scale_fusion PRIVATE Catch2::Catch2WithMain ArmVO)
catch_discover_tests(test_scale_fusion)

add_executable(test_temporal_scale_filter test_temporal_scale_filter.cpp)
target_include_directories(test_temporal_scale_filter PRIVATE ${ARMVO_PRIVATE_TEST_INCLUDE_DIR})
target_link_libraries(test_temporal_scale_filter PRIVATE Catch2::Catch2WithMain ArmVO)
catch_discover_tests(test_temporal_scale_filter)

add_executable(test_semantic_segmentor test_semantic_segmentor.cpp)
target_include_directories(test_semantic_segmentor PRIVATE ${ARMVO_PRIVATE_TEST_INCLUDE_DIR})
target_link_libraries(test_semantic_segmentor PRIVATE Catch2::Catch2WithMain ArmVO opencv_imgproc)
catch_discover_tests(test_semantic_segmentor)
