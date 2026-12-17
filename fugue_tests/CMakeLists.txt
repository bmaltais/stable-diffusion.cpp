# Fugue's engine tests (the fork's own; upstream ignores tests/ for local scripts), needing no model weights and no GPU:
# configure with -DSD_BUILD_TESTS=ON, build, then run ctest.

add_executable(sd-empty-prompt-test empty_prompt_test.cpp)
target_link_libraries(sd-empty-prompt-test PRIVATE ${SD_LIB})
target_include_directories(sd-empty-prompt-test PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/src/core ${PROJECT_BINARY_DIR}/generated)
add_test(NAME empty-prompt COMMAND sd-empty-prompt-test)

add_executable(sd-lokr-forward-test lokr_forward_test.cpp)
target_link_libraries(sd-lokr-forward-test PRIVATE ${SD_LIB})
target_include_directories(sd-lokr-forward-test PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/src/core ${PROJECT_BINARY_DIR}/generated)
add_test(NAME lokr-forward COMMAND sd-lokr-forward-test)

add_executable(sd-h3-stage-test h3_stage_test.cpp)
target_link_libraries(sd-h3-stage-test PRIVATE ${SD_LIB})
target_include_directories(sd-h3-stage-test PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/src/core ${PROJECT_BINARY_DIR}/generated)
add_test(NAME h3-stage COMMAND sd-h3-stage-test)
