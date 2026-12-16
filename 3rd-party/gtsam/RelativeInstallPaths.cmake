# GTSAM 4.2 hard-codes the install prefix for its package config and CMake tools.
# Use relative destinations so that cmake --install --prefix relocates them too.
function(replace_in_file path original replacement)
    file(READ "${path}" contents)
    string(REPLACE "${original}" "${replacement}" updated "${contents}")
    if(NOT updated STREQUAL contents)
        file(WRITE "${path}" "${updated}")
    endif()
endfunction()

replace_in_file(cmake/CMakeLists.txt
    [[set(SCRIPT_INSTALL_DIR "${CMAKE_INSTALL_PREFIX}/]]
    [[set(SCRIPT_INSTALL_DIR "]])
replace_in_file(cmake/GtsamMakeConfigFile.cmake
    [[DESTINATION
			"${CMAKE_INSTALL_PREFIX}/${DEF_INSTALL_CMAKE_DIR}"]]
    [[DESTINATION "${DEF_INSTALL_CMAKE_DIR}"]])
