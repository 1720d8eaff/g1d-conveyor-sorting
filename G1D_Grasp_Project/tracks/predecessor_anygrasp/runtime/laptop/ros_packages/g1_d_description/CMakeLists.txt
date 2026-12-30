cmake_minimum_required(VERSION 3.8)

project(g1_d_description)

find_package(ament_cmake REQUIRED)

# Mesh assets are reused read-only; this package owns the original URDF.
set(G1D_EXTERNAL_MESH_DIR "$ENV{HOME}/g1_ws/src/g1_d_description/meshes" CACHE PATH "Existing G1-D mesh assets")
if(NOT IS_DIRECTORY "${G1D_EXTERNAL_MESH_DIR}")
  message(FATAL_ERROR "Missing existing meshes: ${G1D_EXTERNAL_MESH_DIR}")
endif()
install(DIRECTORY "${G1D_EXTERNAL_MESH_DIR}/" DESTINATION share/${PROJECT_NAME}/meshes)
if(IS_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/g1_d")
  install(DIRECTORY g1_d DESTINATION share/${PROJECT_NAME})
endif()

install(
  FILES
    g1_d_ros.urdf
    g1_d.urdf
    package.xml
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
