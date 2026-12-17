set(version 4.3.0)
find_package(GTSAM ${version} QUIET CONFIG)
if(GTSAM_FOUND AND TARGET gtsam)
    set_property(TARGET gtsam PROPERTY IMPORTED_GLOBAL TRUE)
    message(STATUS "Using installed GTSAM ${GTSAM_VERSION}")
    if(NOT ARMVO_INNER_BUILD)
        list(APPEND ARMVO_PACKAGE_ARGS "-DGTSAM_DIR:PATH=${GTSAM_DIR}")
        set(ARMVO_PACKAGE_ARGS "${ARMVO_PACKAGE_ARGS}" PARENT_SCOPE)
    endif()
    return()
endif()
if(ARMVO_INNER_BUILD)
    message(FATAL_ERROR "The prepared GTSAM installation is missing.")
endif()

set(options ${ARMVO_EXTERNAL_CMAKE_ARGS})
list(FILTER options EXCLUDE REGEX "^-DCMAKE_BUILD_TYPE:")
if(CMAKE_VERSION VERSION_LESS 4.0)
    list(FILTER options EXCLUDE REGEX "^-DCMAKE_POLICY_VERSION_MINIMUM:")
endif()
list(APPEND options
    -DCMAKE_BUILD_TYPE:STRING=Release
    -DGTSAM_CMAKE_CONFIGURATION_TYPES:STRING=Release
    -DBUILD_SHARED_LIBS:BOOL=OFF
    -DCMAKE_POSITION_INDEPENDENT_CODE:BOOL=ON
    -DGTSAM_USE_BOOST_FEATURES:BOOL=OFF
    -DGTSAM_ENABLE_BOOST_SERIALIZATION:BOOL=OFF
    -DGTSAM_BUILD_WITH_MARCH_NATIVE:BOOL=OFF
    -DGTSAM_BUILD_TESTS:BOOL=OFF
    -DGTSAM_INSTALL_CPPUNITLITE:BOOL=OFF
    -DGTSAM_BUILD_EXAMPLES_ALWAYS:BOOL=OFF
    -DGTSAM_BUILD_TIMING_ALWAYS:BOOL=OFF
    -DCMAKE_DISABLE_FIND_PACKAGE_Doxygen:BOOL=ON
    -DGTSAM_BUILD_UNSTABLE:BOOL=OFF
    -DGTSAM_BUILD_PYTHON:BOOL=OFF
    -DGTSAM_INSTALL_MATLAB_TOOLBOX:BOOL=OFF
    -DGTSAM_ENABLE_GEOGRAPHICLIB:BOOL=OFF
    -DGTSAM_USE_SYSTEM_CCOLAMD:BOOL=OFF
    -DCMAKE_DISABLE_FIND_PACKAGE_CHOLMOD:BOOL=ON
    -DGTSAM_SUPPORT_NESTED_DISSECTION:BOOL=OFF
    -DGTSAM_WITH_TBB:BOOL=OFF
    ${ARMVO_DEPENDENCY_INSTALL_ARGS}
)
# Match ArmVO's 32-bit ARM target. AArch64 already includes NEON.
string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" arch)
if(arch MATCHES "^(arm|aarch64)" AND CMAKE_SIZEOF_VOID_P EQUAL 4)
    list(APPEND options "-DGTSAM_COMPILE_OPTIONS_PUBLIC_COMMON:STRING=-mfpu=neon")
endif()

set(repository https://github.com/borglab/gtsam.git)
armvo_dependency_cache(gtsam "${version}" "${repository}" "${options}" "" root)
set(prefix "${root}/install${CMAKE_INSTALL_PREFIX}")
set(package_dir "${prefix}/lib/cmake/GTSAM")
set(ready "${root}/ready")
set(required_files "${ready}" "${root}/build/cmake_install.cmake"
    "${prefix}/lib/libgtsam.a" "${prefix}/lib/libcephes-gtsam.a" "${prefix}/include/gtsam/config.h"
    "${package_dir}/GTSAMConfig.cmake" "${package_dir}/GTSAMConfigVersion.cmake"
    "${package_dir}/GTSAM-exports.cmake" "${package_dir}/GTSAM-exports-release.cmake")
set(cached TRUE)
foreach(path IN LISTS required_files)
    if(NOT EXISTS "${path}")
        set(cached FALSE)
    endif()
endforeach()

if(cached)
    message(STATUS "Using cached GTSAM ${version}: ${prefix}")
else()
    message(STATUS "Will build GTSAM ${version} in ${root}")
    # Retry unfinished installations, including per-configuration build stamps.
    file(GLOB stale_stamps
        "${root}/stamps/armvo_dep_gtsam-configure" "${root}/stamps/*/armvo_dep_gtsam-configure"
        "${root}/stamps/armvo_dep_gtsam-build" "${root}/stamps/*/armvo_dep_gtsam-build"
        "${root}/stamps/armvo_dep_gtsam-install" "${root}/stamps/*/armvo_dep_gtsam-install")
    if(stale_stamps)
        file(REMOVE ${stale_stamps})
    endif()
    # Recursive make inherits the parent's parallel job limit.
    if(CMAKE_GENERATOR MATCHES "Makefiles" AND NOT MSVC)
        set(build_command "$(MAKE)" gtsam)
    else()
        set(build_command "${CMAKE_COMMAND}" --build <BINARY_DIR> --config Release --target gtsam)
    endif()
    ExternalProject_Add(armvo_dep_gtsam
        PREFIX "${root}"
        SOURCE_DIR "${root}/source"
        BINARY_DIR "${root}/build"
        STAMP_DIR "${root}/stamps"
        TMP_DIR "${root}/tmp"
        GIT_REPOSITORY "${repository}"
        GIT_TAG "${version}"
        GIT_SHALLOW TRUE
        GIT_SUBMODULES ""
        UPDATE_COMMAND ""
        LIST_SEPARATOR "|"
        CMAKE_CACHE_ARGS ${options}
        BUILD_COMMAND ${build_command}
        INSTALL_COMMAND "${CMAKE_COMMAND}" -E env "DESTDIR=${root}/install"
            "${CMAKE_COMMAND}" --install <BINARY_DIR> --config Release
        COMMAND "${CMAKE_COMMAND}" -E touch "${ready}"
    )
    list(APPEND ARMVO_DEPENDENCY_TARGETS armvo_dep_gtsam)
endif()

list(APPEND ARMVO_DEPENDENCY_BUILDS "${root}/build")
list(APPEND ARMVO_PACKAGE_ARGS "-DGTSAM_DIR:PATH=${package_dir}")
set(ARMVO_DEPENDENCY_TARGETS "${ARMVO_DEPENDENCY_TARGETS}" PARENT_SCOPE)
set(ARMVO_DEPENDENCY_BUILDS "${ARMVO_DEPENDENCY_BUILDS}" PARENT_SCOPE)
set(ARMVO_PACKAGE_ARGS "${ARMVO_PACKAGE_ARGS}" PARENT_SCOPE)
